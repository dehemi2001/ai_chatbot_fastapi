from __future__ import annotations

import json
from typing import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMClient, LLMError, LLMHealth, StreamEventKind, _ThinkTagSplitter, build_prompt_messages
from app.main import create_app


class FakeLLMClient(LLMClient):
    """Deterministic async mock LLM backend for fast unit/integration tests."""

    def __init__(
        self,
        settings: Settings,
        events: list[tuple[StreamEventKind, str]] | None = None,
        fail: bool = False,
    ) -> None:
        self.settings = settings
        self.manager = None
        self.base_url = settings.llama_server_url
        self.events = events if events is not None else [
            ("token", "Hello"),
            ("token", " from"),
            ("token", " local"),
            ("token", " CPU!"),
        ]
        self.fail = fail
        self.last_messages: list[dict[str, str]] = []
        self.last_thinking: bool = False

    async def close(self) -> None:
        return None

    async def check_health(self, *, check_local_files: bool = True) -> LLMHealth:
        if self.fail:
            return LLMHealth(ready=False, status="offline", detail="Mock offline")
        return LLMHealth(ready=True, status="ok", detail="Mock LLM ready")

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        thinking: bool = False,
    ) -> AsyncIterator[tuple[StreamEventKind, str]]:
        self.last_messages = messages
        self.last_thinking = thinking
        if self.fail:
            raise LLMError("Mock LLM offline")
        for kind, chunk in self.events:
            yield (kind, chunk)


def _parse_sse(raw_body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        auto_start_llama_server=False,
        llama_model_preset="qwen3-0.6b",
        rate_limit_requests=5,
        rate_limit_window_seconds=60,
        max_user_message_chars=200,
    )


def test_index_health_and_config_stateless(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(test_settings)
    app = create_app(settings=test_settings, llm_client=fake_llm)

    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "LocalAI Chat" in page.text
        # Stateless: no server-side visitor tracking cookie issued
        assert "localai_visitor" not in page.cookies

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["llm_ready"] is True
        assert health["model_preset"] == "qwen3-0.6b"
        assert health["supports_thinking"] is True

        cfg = client.get("/api/config").json()
        assert cfg["max_user_message_chars"] == 200
        assert cfg["supports_thinking"] is True
        assert len(cfg["personas"]) == 4


def test_stateless_chat_streaming_and_thinking_mode(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(
        test_settings,
        events=[
            ("thinking", "Let's check 1.10 - 1.00 = 0.10, split by 2 = 0.05."),
            ("token", "The ball costs "),
            ("token", "$0.05."),
        ],
    )
    app = create_app(settings=test_settings, llm_client=fake_llm)

    with TestClient(app) as client:
        resp = client.post(
            "/api/chat",
            json={
                "persona": "tutor",
                "thinking": True,
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                    {"role": "user", "content": "Bat and ball cost $1.10. How much is the ball?"},
                ],
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers.get("x-accel-buffering") == "no"
        assert fake_llm.last_thinking is True

        events = _parse_sse(resp.text)
        thinking_text = "".join(data["content"] for name, data in events if name == "thinking")
        answer_text = "".join(data["content"] for name, data in events if name == "token")
        done_payload = next(data for name, data in events if name == "done")

        assert "0.05" in thinking_text
        assert answer_text == "The ball costs $0.05."
        assert done_payload["thinking"] is True


def test_validation_and_rate_limit(test_settings: Settings) -> None:
    test_settings.rate_limit_requests = 2
    fake_llm = FakeLLMClient(test_settings, events=[("token", "ok")])
    app = create_app(settings=test_settings, llm_client=fake_llm)

    with TestClient(app) as client:
        # Overly long message rejected with 422
        too_long = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "x" * 250}]},
        )
        assert too_long.status_code == 422

        # Last message must be from user
        bad_tail = client.post(
            "/api/chat",
            json={"messages": [{"role": "assistant", "content": "hello"}]},
        )
        assert bad_tail.status_code == 422

        # 3rd request hits rate limit (first two counted above)
        r3 = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers


def test_think_tag_splitter_across_chunk_boundaries() -> None:
    splitter = _ThinkTagSplitter()
    chunks = ["<thi", "nk>step 1 ", "step 2</th", "ink>Final ", "answer!"]
    collected: list[tuple[str, str]] = []
    for c in chunks:
        collected.extend(splitter.feed(c))
    collected.extend(splitter.flush())

    thinking = "".join(text for kind, text in collected if kind == "thinking")
    tokens = "".join(text for kind, text in collected if kind == "token")
    assert thinking == "step 1 step 2"
    assert tokens == "Final answer!"


def test_prompt_context_budget_trimming() -> None:
    history = [
        {"role": "user", "content": f"Message {i}: " + ("word " * 120)}
        for i in range(15)
    ]
    built = build_prompt_messages(
        "assistant",
        history,
        max_history_messages=10,
        ctx_size=2048,
        max_output_tokens=512,
    )
    assert built[0]["role"] == "system"
    assert "Current date:" in built[0]["content"]
    assert built[-1]["content"].startswith("Message 14:")
    assert len(built) < 11
    total_chars = sum(len(m["content"]) for m in built)
    assert total_chars < 5000
