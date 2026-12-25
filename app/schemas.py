from __future__ import annotations

from pydantic import BaseModel, Field

from app.config import PersonaId


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    persona: PersonaId = "assistant"


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    persona: PersonaId | None = None


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    tokens_per_sec: float | None = None
    duration_sec: float | None = None
    created_at: str


class ConversationSummary(BaseModel):
    id: str
    title: str
    persona: str
    created_at: str
    updated_at: str
    message_count: int = 0


class ConversationDetail(BaseModel):
    id: str
    title: str
    persona: str
    created_at: str
    updated_at: str
    messages: list[MessageOut]


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    temperature: float | None = Field(default=None, ge=0.0, le=1.5)
    max_tokens: int | None = Field(default=None, ge=32, le=1024)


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
    active_generations: int
    queued_generations: int


class AppConfigResponse(BaseModel):
    app_name: str
    model_name: str
    model_preset: str
    model_size_mb: int
    est_ram_mb: int
    max_user_message_chars: int
    max_output_tokens: int
    rate_limit_requests: int
    rate_limit_window_seconds: int
    personas: list[PersonaInfo]
