from __future__ import annotations

import json
from typing import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import (
    LLMClient,
    LLMError,
    LLMHealth,
    StreamEventKind,
    _ThinkTagSplitter,
    build_prompt_messages,
    select_auto_temperature,
)
from app.main import create_app
from app.tools import SearchSource, WebSearcher, evaluate_math_in_text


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
        self.last_temperature: float | None = None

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
        self.last_temperature = temperature
        if self.fail:
            raise LLMError("Mock LLM offline")
        for kind, chunk in self.events:
            yield (kind, chunk)


class FakeWebSearcher(WebSearcher):
    """Deterministic mock web searcher so unit tests need zero network access."""

    def __init__(self, sources: list[SearchSource] | None = None) -> None:
        self.sources = sources if sources is not None else [
            SearchSource(
                title="FastAPI — Wikipedia",
                url="https://en.wikipedia.org/wiki/FastAPI",
                snippet="FastAPI is a modern web framework for building APIs with Python.",
                domain="en.wikipedia.org",
            )
        ]
        self.last_query: str = ""

    async def close(self) -> None:
        return None

    async def search(self, query: str) -> list[SearchSource]:
        self.last_query = query
        return self.sources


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
        llama_model_preset="qwen3-0.6b-q5",
        enable_web_search=True,
        rate_limit_requests=5,
        rate_limit_window_seconds=60,
        max_user_message_chars=200,
    )


def test_index_health_and_config_stateless(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(test_settings)
    fake_search = FakeWebSearcher()
    app = create_app(settings=test_settings, llm_client=fake_llm, web_searcher=fake_search)

    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "LocalAI Chat" in page.text
        assert "localai_visitor" not in page.cookies

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["llm_ready"] is True
        assert health["model_preset"] == "qwen3-0.6b-q5"
        assert health["supports_thinking"] is True

        cfg = client.get("/api/config").json()
        assert cfg["max_user_message_chars"] == 200
        assert cfg["supports_thinking"] is True
        assert cfg["web_search_enabled"] is True
        assert "personas" not in cfg


def test_stateless_chat_streaming_thinking_and_web_search(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(
        test_settings,
        events=[
            ("thinking", "Checking search results and calculation."),
            ("token", "FastAPI is a modern Python framework [1]."),
        ],
    )
    fake_search = FakeWebSearcher()
    app = create_app(settings=test_settings, llm_client=fake_llm, web_searcher=fake_search)

    with TestClient(app) as client:
        resp = client.post(
            "/api/chat",
            json={
                "thinking": True,
                "web_search": True,
                "messages": [
                    {"role": "user", "content": "What is FastAPI? Also what is 12 * 12?"},
                ],
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert fake_llm.last_thinking is True
        assert fake_llm.last_temperature == 0.35
        assert fake_search.last_query == "What is FastAPI? Also what is 12 * 12?"

        # System prompt received BOTH live web results and verified exact calculation
        sys_prompt = fake_llm.last_messages[0]["content"]
        assert "[Live Web Search Results]" in sys_prompt
        assert "FastAPI — Wikipedia" in sys_prompt
        assert "[Verified Exact Calculation]" in sys_prompt
        assert "144" in sys_prompt

        events = _parse_sse(resp.text)
        sources_payload = next(data for name, data in events if name == "sources")
        assert len(sources_payload["sources"]) == 1
        assert sources_payload["sources"][0]["domain"] == "en.wikipedia.org"

        done_payload = next(data for name, data in events if name == "done")
        assert done_payload["web_search"] is True
        assert done_payload["math_verified"] is True
        assert done_payload["thinking"] is True


def test_safe_math_evaluator() -> None:
    assert evaluate_math_in_text("What is 4783 * 921?") == ("4783 * 921", "4,405,143")
    assert evaluate_math_in_text("Calculate sqrt(144) + 25 * 4") == ("sqrt(144) + 25 * 4", "112")
    assert evaluate_math_in_text("What is 15% of 2,400?") == ("15% of 2400", "360")
    # Dates and version numbers must NOT trigger false-positive math
    assert evaluate_math_in_text("Today is 2026-12-25") is None
    assert evaluate_math_in_text("Running Python 3.14.6") is None
    # Unsafe huge exponents rejected safely
    assert evaluate_math_in_text("9 ** 999999") is None


def test_validation_and_rate_limit(test_settings: Settings) -> None:
    test_settings.rate_limit_requests = 2
    fake_llm = FakeLLMClient(test_settings, events=[("token", "ok")])
    app = create_app(settings=test_settings, llm_client=fake_llm, web_searcher=FakeWebSearcher([]))

    with TestClient(app) as client:
        too_long = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "x" * 250}]},
        )
        assert too_long.status_code == 422

        bad_tail = client.post(
            "/api/chat",
            json={"messages": [{"role": "assistant", "content": "hello"}]},
        )
        assert bad_tail.status_code == 422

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


def test_auto_temperature_tuning() -> None:
    assert select_auto_temperature("Write a Python binary search function") == 0.35
    assert select_auto_temperature("What is 10 + 20?", math_verified=True) == 0.35
    assert select_auto_temperature("Write a short creative story about Mars") == 0.8
    assert select_auto_temperature("Hello, how are you today?") == 0.6


def test_prompt_context_budget_trimming() -> None:
    history = [
        {"role": "user", "content": f"Message {i}: " + ("word " * 120)}
        for i in range(15)
    ]
    built = build_prompt_messages(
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
