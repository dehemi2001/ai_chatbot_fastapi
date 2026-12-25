from __future__ import annotations

import json
from pathlib import Path
from typing import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMClient, LLMError, LLMHealth, build_prompt_messages
from app.main import create_app


class FakeLLMClient(LLMClient):
    """Deterministic async mock LLM backend for fast unit/integration tests."""

    def __init__(self, settings: Settings, chunks: list[str] | None = None, fail: bool = False) -> None:
        self.settings = settings
        self.manager = None
        self.base_url = settings.llama_server_url
        self.chunks = chunks if chunks is not None else ["Hello", " from", " local", " CPU!"]
        self.fail = fail
        self.last_messages: list[dict[str, str]] = []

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
    ) -> AsyncIterator[str]:
        self.last_messages = messages
        if self.fail:
            raise LLMError("Mock LLM offline")
        for chunk in self.chunks:
            yield chunk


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
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        database_path=str(tmp_path / "test.db"),
        auto_start_llama_server=False,
        rate_limit_requests=5,
        rate_limit_window_seconds=60,
        max_user_message_chars=200,
    )


def test_index_health_and_config(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(test_settings)
    app = create_app(settings=test_settings, llm_client=fake_llm)

    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "LocalAI Chat" in page.text
        assert "localai_visitor" in page.cookies

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["llm_ready"] is True
        assert health["model_preset"] == "qwen2.5-0.5b"

        cfg = client.get("/api/config").json()
        assert cfg["max_user_message_chars"] == 200
        assert len(cfg["personas"]) == 4


def test_conversation_crud_and_visitor_isolation(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(test_settings)
    app = create_app(settings=test_settings, llm_client=fake_llm)

    with TestClient(app) as client_a, TestClient(app) as client_b:
        created = client_a.post("/api/conversations", json={"persona": "coder"})
        assert created.status_code == 201
        conv_id = created.json()["id"]
        assert created.json()["persona"] == "coder"

        # Another visitor cannot see or read client_a's conversation
        assert client_b.get("/api/conversations").json() == []
        assert client_b.get(f"/api/conversations/{conv_id}").status_code == 404

        # Rename conversation
        updated = client_a.patch(
            f"/api/conversations/{conv_id}",
            json={"title": "Python Help", "persona": "tutor"},
        )
        assert updated.status_code == 200
        assert updated.json()["title"] == "Python Help"
        assert updated.json()["persona"] == "tutor"

        # Delete conversation
        deleted = client_a.delete(f"/api/conversations/{conv_id}")
        assert deleted.status_code == 204
        assert client_a.get(f"/api/conversations/{conv_id}").status_code == 404


def test_chat_streaming_persistence_and_regenerate(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(test_settings, chunks=["FastAPI", " is", " awesome!"])
    app = create_app(settings=test_settings, llm_client=fake_llm)

    with TestClient(app) as client:
        conv_id = client.post("/api/conversations", json={"persona": "assistant"}).json()["id"]

        resp = client.post(
            f"/api/conversations/{conv_id}/chat",
            json={"message": "Tell me about FastAPI"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers.get("x-accel-buffering") == "no"

        events = _parse_sse(resp.text)
        event_names = [name for name, _ in events]
        assert "meta" in event_names
        assert "token" in event_names
        assert "done" in event_names

        streamed = "".join(data["content"] for name, data in events if name == "token")
        assert streamed == "FastAPI is awesome!"

        # Title auto-generated from first user prompt and messages persisted
        detail = client.get(f"/api/conversations/{conv_id}").json()
        assert detail["title"] == "Tell me about FastAPI"
        assert len(detail["messages"]) == 2
        assert detail["messages"][0]["role"] == "user"
        assert detail["messages"][1]["content"] == "FastAPI is awesome!"

        # Regenerate replaces last assistant reply
        fake_llm.chunks = ["Regenerated", " reply!"]
        regen = client.post(f"/api/conversations/{conv_id}/regenerate")
        assert regen.status_code == 200
        regen_events = _parse_sse(regen.text)
        regen_text = "".join(data["content"] for name, data in regen_events if name == "token")
        assert regen_text == "Regenerated reply!"

        detail_after = client.get(f"/api/conversations/{conv_id}").json()
        assert len(detail_after["messages"]) == 2
        assert detail_after["messages"][1]["content"] == "Regenerated reply!"


def test_rate_limit_and_message_length_guard(test_settings: Settings) -> None:
    test_settings.rate_limit_requests = 2
    fake_llm = FakeLLMClient(test_settings, chunks=["ok"])
    app = create_app(settings=test_settings, llm_client=fake_llm)

    with TestClient(app) as client:
        conv_id = client.post("/api/conversations", json={}).json()["id"]

        # Overly long message rejected with 422
        too_long = client.post(
            f"/api/conversations/{conv_id}/chat",
            json={"message": "x" * 250},
        )
        assert too_long.status_code == 422

        # Note: first request counted against rate limit; next 2 trigger 429 on 3rd total
        r1 = client.post(f"/api/conversations/{conv_id}/chat", json={"message": "hi"})
        assert r1.status_code == 200

        r2 = client.post(f"/api/conversations/{conv_id}/chat", json={"message": "hi again"})
        assert r2.status_code == 429
        assert "Retry-After" in r2.headers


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
    # Latest message is always preserved, and total prompt fits well inside budget
    assert built[-1]["content"].startswith("Message 14:")
    assert len(built) < 11
    total_chars = sum(len(m["content"]) for m in built)
    assert total_chars < 5000
