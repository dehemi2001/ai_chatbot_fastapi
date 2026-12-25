from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import PERSONAS, Settings, get_settings
from app.database import Database
from app.llm import LLMClient, LLMError, LlamaServerManager, build_prompt_messages
from app.rate_limit import GenerationQueue, QueueFullError, SlidingWindowRateLimiter
from app.schemas import (
    AppConfigResponse,
    ChatRequest,
    ConversationCreate,
    ConversationDetail,
    ConversationSummary,
    ConversationUpdate,
    HealthResponse,
    PersonaInfo,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("localai.app")

VISITOR_COOKIE = "localai_visitor"
VISITOR_COOKIE_MAX_AGE = 60 * 60 * 24 * 180  # 180 days
SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _make_title_from_message(text: str) -> str:
    cleaned = re.sub(r"[`*_#>~\[\]\(\)]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= 48:
        return cleaned
    trimmed = cleaned[:48].rsplit(" ", 1)[0].strip()
    return (trimmed or cleaned[:48]).rstrip(".,;:!?") + "..."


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
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db = Database(cfg.resolved_database_path)
        await db.connect()

        manager = LlamaServerManager(cfg)
        client = llm_client or LLMClient(cfg, manager=manager)

        app.state.settings = cfg
        app.state.db = db
        app.state.llm_manager = manager
        app.state.llm_client = client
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
            if llm_client is None:
                await client.close()
                manager.stop()
            await db.close()

    app = FastAPI(
        title=cfg.app_name,
        description="100% self-hosted local LLM chatbot built with FastAPI and llama.cpp.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app_dir = Path(__file__).resolve().parent
    templates = Jinja2Templates(directory=str(app_dir / "templates"))
    app.mount("/static", StaticFiles(directory=str(app_dir / "static")), name="static")

    @app.middleware("http")
    async def ensure_visitor_cookie(request: Request, call_next: Any) -> Response:
        visitor_id = request.cookies.get(VISITOR_COOKIE)
        is_new = not visitor_id or len(visitor_id) > 64 or not visitor_id.isalnum()
        if is_new:
            visitor_id = uuid4().hex

        request.state.visitor_id = visitor_id
        response: Response = await call_next(request)

        if is_new:
            response.set_cookie(
                key=VISITOR_COOKIE,
                value=visitor_id,
                max_age=VISITOR_COOKIE_MAX_AGE,
                httponly=True,
                samesite="lax",
                secure=cfg.cookie_secure,
            )
        return response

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
        return HealthResponse(
            status="ok",
            llm_ready=llm_health.ready,
            llm_status=llm_health.status,
            llm_detail=llm_health.detail,
            model_name=cfg.active_preset.display_name,
            model_preset=cfg.active_preset.id,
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
            max_user_message_chars=cfg.max_user_message_chars,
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

    @app.get("/api/conversations", response_model=list[ConversationSummary], tags=["Conversations"])
    async def list_conversations(request: Request) -> list[ConversationSummary]:
        db: Database = request.app.state.db
        rows = await db.list_conversations(request.state.visitor_id)
        return [ConversationSummary(**row) for row in rows]

    @app.post(
        "/api/conversations",
        response_model=ConversationSummary,
        status_code=status.HTTP_201_CREATED,
        tags=["Conversations"],
    )
    async def create_conversation(
        payload: ConversationCreate,
        request: Request,
    ) -> ConversationSummary:
        db: Database = request.app.state.db
        row = await db.create_conversation(
            visitor_id=request.state.visitor_id,
            title=payload.title,
            persona=payload.persona,
        )
        return ConversationSummary(**row)

    @app.get(
        "/api/conversations/{conversation_id}",
        response_model=ConversationDetail,
        tags=["Conversations"],
    )
    async def get_conversation(conversation_id: str, request: Request) -> ConversationDetail:
        db: Database = request.app.state.db
        conv = await db.get_conversation(conversation_id, request.state.visitor_id)
        if conv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
        return ConversationDetail(**conv)

    @app.patch(
        "/api/conversations/{conversation_id}",
        response_model=ConversationSummary,
        tags=["Conversations"],
    )
    async def update_conversation(
        conversation_id: str,
        payload: ConversationUpdate,
        request: Request,
    ) -> ConversationSummary:
        db: Database = request.app.state.db
        updated = await db.update_conversation(
            conversation_id,
            request.state.visitor_id,
            title=payload.title,
            persona=payload.persona,
        )
        if updated is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
        return ConversationSummary(**updated)

    @app.delete(
        "/api/conversations/{conversation_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["Conversations"],
    )
    async def delete_conversation(conversation_id: str, request: Request) -> Response:
        db: Database = request.app.state.db
        deleted = await db.delete_conversation(conversation_id, request.state.visitor_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    async def _stream_assistant_reply(
        *,
        request: Request,
        conversation_id: str,
        persona_id: str,
        title: str,
        user_message_id: int | None,
        temperature: float | None,
        max_tokens: int | None,
    ) -> AsyncIterator[str]:
        db: Database = request.app.state.db
        llm: LLMClient = request.app.state.llm_client
        queue: GenerationQueue = request.app.state.gen_queue

        persona = PERSONAS.get(persona_id, PERSONAS["assistant"])
        effective_temp = temperature if temperature is not None else persona.temperature
        effective_max_tokens = min(
            max_tokens if max_tokens is not None else cfg.max_output_tokens,
            cfg.max_output_tokens,
        )

        yield _sse_event(
            "meta",
            {
                "conversation_id": conversation_id,
                "title": title,
                "user_message_id": user_message_id,
            },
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

        collected: list[str] = []
        token_chunks = 0
        started_at: float | None = None

        try:
            async with queue.slot():
                if await request.is_disconnected():
                    return

                yield _sse_event(
                    "status",
                    {"state": "generating", "message": "Generating locally..."},
                )

                history = await db.get_messages(conversation_id)
                prompt_messages = build_prompt_messages(
                    persona_id,
                    history,
                    max_history_messages=cfg.max_history_messages,
                    ctx_size=cfg.llama_ctx_size,
                    max_output_tokens=effective_max_tokens,
                )

                started_at = time.perf_counter()
                async for piece in llm.stream_chat(
                    prompt_messages,
                    temperature=effective_temp,
                    max_tokens=effective_max_tokens,
                ):
                    if await request.is_disconnected():
                        break
                    collected.append(piece)
                    token_chunks += 1
                    yield _sse_event("token", {"content": piece})

        except QueueFullError as exc:
            yield _sse_event("error", {"message": str(exc)})
            return
        except LLMError as exc:
            yield _sse_event("error", {"message": str(exc)})
            return
        except asyncio.CancelledError:
            # Client aborted mid-stream; persist partial reply below if non-empty
            pass
        except Exception as exc:
            logger.exception("Unexpected error during chat stream")
            yield _sse_event("error", {"message": f"Unexpected server error: {exc}"})
            return

        full_text = "".join(collected).strip()
        duration = max(0.01, time.perf_counter() - started_at) if started_at else 0.0
        tok_per_sec = round(token_chunks / duration, 1) if duration > 0 and token_chunks > 0 else None
        duration_rounded = round(duration, 2) if started_at else None

        if full_text:
            saved = await db.add_message(
                conversation_id,
                "assistant",
                full_text,
                tokens_per_sec=tok_per_sec,
                duration_sec=duration_rounded,
            )
            yield _sse_event(
                "done",
                {
                    "message_id": saved["id"],
                    "tokens": token_chunks,
                    "tokens_per_sec": tok_per_sec,
                    "duration_sec": duration_rounded,
                },
            )
        else:
            yield _sse_event(
                "done",
                {
                    "message_id": None,
                    "tokens": 0,
                    "tokens_per_sec": None,
                    "duration_sec": duration_rounded,
                },
            )

    def _enforce_limits(request: Request) -> None:
        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        queue: GenerationQueue = request.app.state.gen_queue

        client_ip = _get_client_ip(request)
        allowed, retry_after = limiter.check(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit reached ({cfg.rate_limit_requests} messages / {cfg.rate_limit_window_seconds}s). Try again in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

        if not queue.can_enqueue():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The local 1-OCPU server is currently at max queue capacity. Please retry shortly.",
            )

    @app.post("/api/conversations/{conversation_id}/chat", tags=["Chat"])
    async def chat_stream(
        conversation_id: str,
        payload: ChatRequest,
        request: Request,
    ) -> StreamingResponse:
        _enforce_limits(request)

        user_text = payload.message.strip()
        if not user_text:
            raise HTTPException(status_code=422, detail="Message cannot be empty.")
        if len(user_text) > cfg.max_user_message_chars:
            raise HTTPException(
                status_code=422,
                detail=f"Message exceeds {cfg.max_user_message_chars} character limit.",
            )

        db: Database = request.app.state.db
        conv = await db.get_conversation(conversation_id, request.state.visitor_id)
        if conv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

        saved_user = await db.add_message(conversation_id, "user", user_text)

        title = conv["title"]
        if title == "New Chat" and len(conv["messages"]) == 0:
            title = _make_title_from_message(user_text)
            await db.update_conversation(conversation_id, request.state.visitor_id, title=title)

        return StreamingResponse(
            _stream_assistant_reply(
                request=request,
                conversation_id=conversation_id,
                persona_id=conv["persona"],
                title=title,
                user_message_id=saved_user["id"],
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    @app.post("/api/conversations/{conversation_id}/regenerate", tags=["Chat"])
    async def regenerate_stream(
        conversation_id: str,
        request: Request,
    ) -> StreamingResponse:
        _enforce_limits(request)

        db: Database = request.app.state.db
        conv = await db.get_conversation(conversation_id, request.state.visitor_id)
        if conv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

        if not conv["messages"]:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No messages to regenerate.")

        await db.delete_last_assistant_message(conversation_id)
        remaining = await db.get_messages(conversation_id)
        if not remaining or remaining[-1]["role"] != "user":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot regenerate without a preceding user message.",
            )

        return StreamingResponse(
            _stream_assistant_reply(
                request=request,
                conversation_id=conversation_id,
                persona_id=conv["persona"],
                title=conv["title"],
                user_message_id=remaining[-1]["id"],
                temperature=None,
                max_tokens=None,
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    return app


app = create_app()
