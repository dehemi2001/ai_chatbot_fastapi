from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.config import PersonaId


class ChatMessageIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=6000)


class ChatRequest(BaseModel):
    messages: list[ChatMessageIn] = Field(..., min_length=1, max_length=40)
    persona: PersonaId = "assistant"
    thinking: bool = False
    web_search: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=1.5)
    max_tokens: int | None = Field(default=None, ge=32, le=1280)


class PersonaInfo(BaseModel):
    id: str
    name: str
    description: str
    temperature: float


class HealthResponse(BaseModel):
    status: str
    llm_ready: bool
    llm_status: str
    llm_detail: str
    model_name: str
    model_preset: str
    supports_thinking: bool
    active_generations: int
    queued_generations: int


class AppConfigResponse(BaseModel):
    app_name: str
    model_name: str
    model_preset: str
    model_size_mb: int
    est_ram_mb: int
    supports_thinking: bool
    web_search_enabled: bool
    max_user_message_chars: int
    max_history_messages: int
    max_output_tokens: int
    rate_limit_requests: int
    rate_limit_window_seconds: int
    personas: list[PersonaInfo]
