from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import PERSONAS, Settings, get_settings
from app.llm import LLMClient, LLMError, LlamaServerManager, build_prompt_messages
from app.rate_limit import GenerationQueue, QueueFullError, SlidingWindowRateLimiter
from app.schemas import (
    AppConfigResponse,
    ChatRequest,
    HealthResponse,
    PersonaInfo,
)
from app.tools import SearchSource, WebSearcher, evaluate_math_in_text, format_grounding_context

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("localai.app")

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    web_searcher: WebSearcher | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        manager = LlamaServerManager(cfg)
        client = llm_client or LLMClient(cfg, manager=manager)
        searcher = web_searcher or WebSearcher(
            max_results=cfg.web_search_max_results,
            timeout_seconds=cfg.web_search_timeout_seconds,
        )

        app.state.settings = cfg
        app.state.llm_manager = manager
        app.state.llm_client = client
        app.state.web_searcher = searcher
        app.state.rate_limiter = SlidingWindowRateLimiter(
            max_requests=cfg.rate_limit_requests,
            window_seconds=cfg.rate_limit_window_seconds,
        )
        app.state.gen_queue = GenerationQueue(
            max_concurrent=cfg.max_concurrent_generations,
            max_queue_size=cfg.max_queue_size,
        )

        if llm_client is None:
            await manager.start_if_configured(client)

        try:
            yield
        finally:
            if web_searcher is None:
                await searcher.close()
            if llm_client is None:
                await client.close()
                manager.stop()

    app = FastAPI(
        title=cfg.app_name,
        description="100% self-hosted stateless local LLM chatbot with live Web Search & Deep Think.",
        version="1.2.0",
        lifespan=lifespan,
    )

    app_dir = Path(__file__).resolve().parent
    templates = Jinja2Templates(directory=str(app_dir / "templates"))
    app.mount("/static", StaticFiles(directory=str(app_dir / "static")), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "app_name": cfg.app_name,
                "model_name": cfg.active_preset.display_name,
                "current_year": datetime.now().year,
            },
        )

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> HealthResponse:
        llm: LLMClient = request.app.state.llm_client
        queue: GenerationQueue = request.app.state.gen_queue
        llm_health = await llm.check_health()
        preset = cfg.active_preset
        return HealthResponse(
            status="ok",
            llm_ready=llm_health.ready,
            llm_status=llm_health.status,
            llm_detail=llm_health.detail,
            model_name=preset.display_name,
            model_preset=preset.id,
            supports_thinking=preset.supports_thinking,
            active_generations=queue.active_count,
            queued_generations=queue.waiting_count,
        )

    @app.get("/api/config", response_model=AppConfigResponse, tags=["System"])
    async def get_config() -> AppConfigResponse:
        preset = cfg.active_preset
        return AppConfigResponse(
            app_name=cfg.app_name,
            model_name=preset.display_name,
            model_preset=preset.id,
            model_size_mb=preset.file_size_mb,
            est_ram_mb=preset.est_ram_mb,
            supports_thinking=preset.supports_thinking,
            web_search_enabled=cfg.enable_web_search,
            max_user_message_chars=cfg.max_user_message_chars,
            max_history_messages=cfg.max_history_messages,
            max_output_tokens=cfg.max_output_tokens,
            rate_limit_requests=cfg.rate_limit_requests,
            rate_limit_window_seconds=cfg.rate_limit_window_seconds,
            personas=[
                PersonaInfo(
                    id=p.id,
                    name=p.name,
                    description=p.description,
                    temperature=p.temperature,
                )
                for p in PERSONAS.values()
            ],
        )

    def _enforce_limits(request: Request) -> None:
        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        queue: GenerationQueue = request.app.state.gen_queue

        client_ip = _get_client_ip(request)
        allowed, retry_after = limiter.check(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"Rate limit reached ({cfg.rate_limit_requests} messages / "
                    f"{cfg.rate_limit_window_seconds}s). Try again in {retry_after}s."
                ),
                headers={"Retry-After": str(retry_after)},
            )

        if not queue.can_enqueue():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The local 1-OCPU server is currently at max queue capacity. Please retry shortly.",
            )

    @app.post("/api/chat", tags=["Chat"])
    async def chat_stream(
        payload: ChatRequest,
        request: Request,
    ) -> StreamingResponse:
        _enforce_limits(request)

        cleaned_history = [
            {"role": m.role, "content": m.content.strip()}
            for m in payload.messages
            if m.content.strip()
        ]
        if not cleaned_history or cleaned_history[-1]["role"] != "user":
            raise HTTPException(
                status_code=422,
                detail="The last message in `messages` must be a non-empty user message.",
            )

        latest_user_msg = cleaned_history[-1]["content"]
        if len(latest_user_msg) > cfg.max_user_message_chars:
            raise HTTPException(
                status_code=422,
                detail=f"Message exceeds {cfg.max_user_message_chars} character limit.",
            )

        use_thinking = bool(payload.thinking and cfg.active_preset.supports_thinking)
        use_web_search = bool(payload.web_search and cfg.enable_web_search)
        persona = PERSONAS.get(payload.persona, PERSONAS["assistant"])
        effective_temp = payload.temperature if payload.temperature is not None else persona.temperature
        token_cap = cfg.max_thinking_output_tokens if use_thinking else cfg.max_output_tokens
        effective_max_tokens = min(
            payload.max_tokens if payload.max_tokens is not None else token_cap,
            token_cap,
        )

        # Safe exact math evaluation (0 MB RAM, <1 ms)
        math_result = evaluate_math_in_text(latest_user_msg)

        async def event_generator() -> AsyncIterator[str]:
            llm: LLMClient = request.app.state.llm_client
            searcher: WebSearcher = request.app.state.web_searcher
            queue: GenerationQueue = request.app.state.gen_queue

            sources: list[SearchSource] = []
            if use_web_search:
                yield _sse_event(
                    "status",
                    {"state": "searching", "message": "Searching the web..."},
                )
                try:
                    sources = await searcher.search(latest_user_msg)
                except Exception as exc:
                    logger.warning("Web search failed gracefully: %s", exc)
                    sources = []

                if await request.is_disconnected():
                    return

                if sources:
                    yield _sse_event(
                        "sources",
                        {"sources": [s.to_dict() for s in sources]},
                    )

            grounding_context = format_grounding_context(sources, math_result)
            prompt_messages = build_prompt_messages(
                payload.persona,
                cleaned_history,
                max_history_messages=cfg.max_history_messages,
                ctx_size=cfg.llama_ctx_size,
                max_output_tokens=effective_max_tokens,
                extra_context=grounding_context,
            )

            position = queue.estimate_position()
            if position > 0:
                yield _sse_event(
                    "status",
                    {
                        "state": "queued",
                        "position": position,
                        "message": f"Queued on local CPU (position #{position})...",
                    },
                )

            token_chunks = 0
            started_at: float | None = None

            try:
                async with queue.slot():
                    if await request.is_disconnected():
                        return

                    yield _sse_event(
                        "status",
                        {
                            "state": "generating",
                            "message": "Thinking locally..." if use_thinking else "Generating locally...",
                        },
                    )

                    started_at = time.perf_counter()
                    async for kind, piece in llm.stream_chat(
                        prompt_messages,
                        temperature=effective_temp,
                        max_tokens=effective_max_tokens,
                        thinking=use_thinking,
                    ):
                        if await request.is_disconnected():
                            break
                        token_chunks += 1
                        yield _sse_event(kind, {"content": piece})

            except QueueFullError as exc:
                yield _sse_event("error", {"message": str(exc)})
                return
            except LLMError as exc:
                yield _sse_event("error", {"message": str(exc)})
                return
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.exception("Unexpected error during chat stream")
                yield _sse_event("error", {"message": f"Unexpected server error: {exc}"})
                return

            duration = max(0.01, time.perf_counter() - started_at) if started_at else 0.0
            tok_per_sec = round(token_chunks / duration, 1) if duration > 0 and token_chunks > 0 else None
            duration_rounded = round(duration, 2) if started_at else None

            yield _sse_event(
                "done",
                {
                    "tokens": token_chunks,
                    "tokens_per_sec": tok_per_sec,
                    "duration_sec": duration_rounded,
                    "thinking": use_thinking,
                    "web_search": bool(sources),
                    "math_verified": math_result is not None,
                },
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    return app


app = create_app()
