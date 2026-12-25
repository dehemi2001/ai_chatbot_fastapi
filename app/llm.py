from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal
from urllib.parse import urlparse

import httpx

from app.config import GENERAL_SYSTEM_PROMPT, Settings

logger = logging.getLogger("localai.llm")

StreamEventKind = Literal["thinking", "token"]

_CODE_INTENT_RE = re.compile(
    r"```|\b(?:python|javascript|typescript|java|c\+\+|rust|golang|sql|html|css|bash|powershell|"
    r"fastapi|django|react|docker|nginx|linux|git|regex|json|yaml|api|function|class|script|"
    r"algorithm|debug|traceback|exception|compile|syntax|refactor|binary search|sort)\b",
    re.IGNORECASE,
)
_CREATIVE_INTENT_RE = re.compile(
    r"\b(?:story|poem|haiku|creative|brainstorm|slogan|tagline|joke|riddle|fiction|novel|lyrics|dialogue|essay)\b",
    re.IGNORECASE,
)


def select_auto_temperature(
    user_text: str,
    *,
    default_temperature: float = 0.6,
    math_verified: bool = False,
) -> float:
    """Automatically tune temperature for small local models based on prompt intent."""
    if math_verified or _CODE_INTENT_RE.search(user_text):
        return 0.35
    if _CREATIVE_INTENT_RE.search(user_text):
        return 0.8
    return default_temperature


class LLMError(Exception):
    """Raised when the local LLM backend fails or is unavailable."""


@dataclass
class LLMHealth:
    ready: bool
    status: str  # "ok" | "loading" | "offline" | "setup_required"
    detail: str


def build_prompt_messages(
    history: list[dict[str, Any]],
    *,
    max_history_messages: int,
    ctx_size: int,
    max_output_tokens: int,
    extra_context: str = "",
) -> list[dict[str, str]]:
    """Construct a context-safe chat message list for a small local LLM."""
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    system_content = f"{GENERAL_SYSTEM_PROMPT} Current date: {today_utc}."
    if extra_context.strip():
        system_content = f"{system_content}\n\n{extra_context.strip()}"
    system_msg = {
        "role": "system",
        "content": system_content,
    }

    # Conservative character budget (~3 chars/token leaves plenty of headroom for code/punctuation)
    available_prompt_tokens = max(400, ctx_size - max_output_tokens - 160)
    char_budget = max(1200, available_prompt_tokens * 3)
    used_chars = len(system_msg["content"])

    recent = history[-max_history_messages:] if max_history_messages > 0 else []
    selected_reversed: list[dict[str, str]] = []

    for msg in reversed(recent):
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        if not content or role not in ("user", "assistant"):
            continue

        msg_len = len(content) + 24
        if selected_reversed and (used_chars + msg_len > char_budget):
            break

        selected_reversed.append({"role": role, "content": content})
        used_chars += msg_len

    selected_reversed.reverse()
    return [system_msg, *selected_reversed]


class _ThinkTagSplitter:
    """Fallback parser if raw <think>...</think> tags ever appear inside delta.content."""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, text: str) -> list[tuple[StreamEventKind, str]]:
        self._buf += text
        out: list[tuple[StreamEventKind, str]] = []

        while self._buf:
            tag = self.CLOSE_TAG if self._in_think else self.OPEN_TAG
            idx = self._buf.find(tag)
            if idx != -1:
                before = self._buf[:idx]
                if before:
                    out.append(("thinking" if self._in_think else "token", before))
                self._buf = self._buf[idx + len(tag) :]
                self._in_think = not self._in_think
                continue

            # Keep a tiny tail in case a tag is split across chunk boundaries
            keep = len(tag) - 1
            if len(self._buf) > keep:
                emit = self._buf[:-keep]
                self._buf = self._buf[-keep:]
                out.append(("thinking" if self._in_think else "token", emit))
            break

        return out

    def flush(self) -> list[tuple[StreamEventKind, str]]:
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        return [("thinking" if self._in_think else "token", rem)]


class LlamaServerManager:
    """Optional local process supervisor for llama-server (great for dev; disable under systemd)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._process: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def missing_artifacts(self) -> list[str]:
        missing: list[str] = []
        if not self.settings.resolved_llama_bin.exists():
            missing.append(f"llama-server binary ({self.settings.resolved_llama_bin})")
        if not self.settings.resolved_model_path.exists():
            missing.append(f"GGUF model ({self.settings.resolved_model_path})")
        return missing

    def build_command(self) -> list[str]:
        parsed = urlparse(self.settings.llama_server_url)
        host = parsed.hostname or "127.0.0.1"
        port = str(parsed.port or 8081)

        cmd = [
            str(self.settings.resolved_llama_bin),
            "--model",
            str(self.settings.resolved_model_path),
            "--host",
            host,
            "--port",
            port,
            "--ctx-size",
            str(self.settings.llama_ctx_size),
            "--threads",
            str(self.settings.llama_threads),
            "--parallel",
            str(self.settings.llama_parallel),
            "--jinja",
            "--no-webui",
        ]

        cache_type = self.settings.llama_cache_type.strip().lower()
        if cache_type and cache_type != "f16":
            cmd.extend(["--cache-type-k", cache_type, "--cache-type-v", cache_type])

        return cmd

    async def start_if_configured(self, client: LLMClient) -> None:
        if not self.settings.auto_start_llama_server:
            logger.info(
                "AUTO_START_LLAMA_SERVER=false; expecting external llama-server at %s",
                self.settings.llama_server_url,
            )
            return

        health = await client.check_health(check_local_files=False)
        if health.status in ("ok", "loading"):
            logger.info("Detected running llama-server at %s (status=%s)", self.settings.llama_server_url, health.status)
            return

        missing = self.missing_artifacts()
        if missing:
            logger.warning(
                "Local LLM runtime not yet downloaded (%s). Run `python scripts/setup_runtime.py` to install.",
                ", ".join(missing),
            )
            return

        cmd = self.build_command()
        log_path: Path = self.settings.base_dir / "data" / "llama-server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(log_path, "ab")

        logger.info("Starting local llama-server: %s", " ".join(cmd))
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            cwd=str(self.settings.resolved_llama_bin.parent),
        )

        for _ in range(30):
            if self._process.poll() is not None:
                logger.error("llama-server exited prematurely with code %s. Check %s", self._process.returncode, log_path)
                break
            health = await client.check_health(check_local_files=False)
            if health.ready:
                logger.info("llama-server is ready at %s", self.settings.llama_server_url)
                break
            await asyncio.sleep(0.5)

    def stop(self) -> None:
        if self._process is not None and self._process.poll() is None:
            logger.info("Stopping managed llama-server (pid=%s)", self._process.pid)
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None

        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None


class LLMClient:
    """Async streaming client for llama.cpp's OpenAI-compatible llama-server."""

    def __init__(self, settings: Settings, manager: LlamaServerManager | None = None) -> None:
        self.settings = settings
        self.manager = manager
        self.base_url = settings.llama_server_url.rstrip("/")
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=5.0,
                read=float(settings.generation_timeout_seconds),
                write=15.0,
                pool=5.0,
            )
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def check_health(self, *, check_local_files: bool = True) -> LLMHealth:
        try:
            resp = await self._http.get(f"{self.base_url}/health", timeout=2.5)
            if resp.status_code == 200:
                return LLMHealth(ready=True, status="ok", detail="Local LLM engine ready")
            if resp.status_code == 503:
                return LLMHealth(ready=False, status="loading", detail="Model is loading into RAM...")
            return LLMHealth(
                ready=False,
                status="offline",
                detail=f"llama-server returned HTTP {resp.status_code}",
            )
        except httpx.HTTPError:
            if check_local_files and self.manager and self.settings.auto_start_llama_server:
                missing = self.manager.missing_artifacts()
                if missing:
                    return LLMHealth(
                        ready=False,
                        status="setup_required",
                        detail="Run `python scripts/setup_runtime.py` to download llama-server and the GGUF model.",
                    )
            return LLMHealth(
                ready=False,
                status="offline",
                detail=f"Cannot reach llama-server at {self.base_url}. Ensure the service is running.",
            )

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        thinking: bool = False,
    ) -> AsyncIterator[tuple[StreamEventKind, str]]:
        payload: dict[str, Any] = {
            "model": self.settings.active_preset.id,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "top_p": self.settings.default_top_p,
            "repeat_penalty": self.settings.default_repeat_penalty,
            "max_tokens": max_tokens,
        }

        if self.settings.active_preset.supports_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}

        splitter = _ThinkTagSplitter()

        try:
            async with self._http.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json=payload,
            ) as response:
                if response.status_code == 503:
                    raise LLMError("The local model is still loading into memory. Please wait a few seconds and try again.")
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")[:300]
                    raise LLMError(f"Local LLM returned error {response.status_code}: {body}")

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue

                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk.get("choices")
                    if not choices:
                        continue

                    delta = choices[0].get("delta") or {}

                    reasoning = delta.get("reasoning_content")
                    if reasoning:
                        yield ("thinking", reasoning)

                    content = delta.get("content")
                    if content:
                        for kind, piece in splitter.feed(content):
                            if piece:
                                yield (kind, piece)

                for kind, piece in splitter.flush():
                    if piece:
                        yield (kind, piece)

        except httpx.ConnectError as exc:
            raise LLMError(
                "Local LLM server is offline. Run `python scripts/setup_runtime.py` or start `llama-server`."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise LLMError("Generation timed out on CPU. Try a shorter prompt or disable Deep Think.") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Connection to local LLM failed: {exc}") from exc
