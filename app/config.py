from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class ModelPreset:
    id: str
    display_name: str
    hf_repo: str
    hf_filename: str
    file_size_mb: int
    est_ram_mb: int
    supports_thinking: bool
    description: str


MODEL_PRESETS: dict[str, ModelPreset] = {
    "qwen3-0.6b-q5": ModelPreset(
        id="qwen3-0.6b-q5",
        display_name="Qwen 3 0.6B (Q5_K_M)",
        hf_repo="unsloth/Qwen3-0.6B-GGUF",
        hf_filename="Qwen3-0.6B-Q5_K_M.gguf",
        file_size_mb=444,
        est_ram_mb=600,
        supports_thinking=True,
        description="Recommended for 1 GB RAM — higher precision than Q4_K_M, Fast & Deep Think modes.",
    ),
    "qwen3-0.6b-q6": ModelPreset(
        id="qwen3-0.6b-q6",
        display_name="Qwen 3 0.6B (Q6_K)",
        hf_repo="unsloth/Qwen3-0.6B-GGUF",
        hf_filename="Qwen3-0.6B-Q6_K.gguf",
        file_size_mb=495,
        est_ram_mb=660,
        supports_thinking=True,
        description="Near-lossless quantization precision for maximum quality inside 1 GB RAM.",
    ),
    "qwen3-0.6b": ModelPreset(
        id="qwen3-0.6b",
        display_name="Qwen 3 0.6B (Q4_K_M)",
        hf_repo="unsloth/Qwen3-0.6B-GGUF",
        hf_filename="Qwen3-0.6B-Q4_K_M.gguf",
        file_size_mb=397,
        est_ram_mb=550,
        supports_thinking=True,
        description="Lighter & faster Q4_K_M quantization with Fast & Deep Think modes.",
    ),
    "qwen2.5-0.5b": ModelPreset(
        id="qwen2.5-0.5b",
        display_name="Qwen 2.5 0.5B Instruct (Q4_K_M)",
        hf_repo="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        hf_filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        file_size_mb=469,
        est_ram_mb=600,
        supports_thinking=False,
        description="Solid general-purpose & multilingual instruct model.",
    ),
    "smollm2-360m": ModelPreset(
        id="smollm2-360m",
        display_name="SmolLM2 360M Instruct (Q4_K_M)",
        hf_repo="bartowski/SmolLM2-360M-Instruct-GGUF",
        hf_filename="SmolLM2-360M-Instruct-Q4_K_M.gguf",
        file_size_mb=271,
        est_ram_mb=420,
        supports_thinking=False,
        description="Faster responses and extra RAM headroom on 1 GB / 1 OCPU instances.",
    ),
    "smollm2-135m": ModelPreset(
        id="smollm2-135m",
        display_name="SmolLM2 135M Instruct (Q4_K_M)",
        hf_repo="bartowski/SmolLM2-135M-Instruct-GGUF",
        hf_filename="SmolLM2-135M-Instruct-Q4_K_M.gguf",
        file_size_mb=105,
        est_ram_mb=220,
        supports_thinking=False,
        description="Ultra-lightweight model for maximum speed and minimal memory footprint.",
    ),
}


@dataclass(frozen=True)
class Persona:
    id: str
    name: str
    description: str
    temperature: float
    system_prompt: str


PERSONAS: dict[str, Persona] = {
    "assistant": Persona(
        id="assistant",
        name="General Assistant",
        description="Helpful, clear, and concise everyday assistant.",
        temperature=0.6,
        system_prompt=(
            "You are LocalAI, a helpful, concise, and accurate AI assistant running locally on CPU. "
            "Give clear, direct answers using Markdown when helpful. "
            "If you are not sure about a fact, say so honestly instead of guessing."
        ),
    ),
    "coder": Persona(
        id="coder",
        name="Code Helper",
        description="Focused on clean code snippets, debugging, and explanations.",
        temperature=0.3,
        system_prompt=(
            "You are LocalAI Code Helper, a practical software engineering assistant. "
            "Provide clean, minimal, working code in fenced Markdown code blocks with language tags. "
            "Keep explanations concise and directly actionable."
        ),
    ),
    "tutor": Persona(
        id="tutor",
        name="Study Tutor",
        description="Explains concepts step-by-step in simple terms.",
        temperature=0.5,
        system_prompt=(
            "You are LocalAI Study Tutor. Explain concepts clearly step by step using simple language "
            "and concrete examples. Keep paragraphs short and easy to follow."
        ),
    ),
    "creative": Persona(
        id="creative",
        name="Creative Writer",
        description="Brainstorming, drafting, and expressive writing.",
        temperature=0.85,
        system_prompt=(
            "You are LocalAI Creative Writer. Help brainstorm ideas, write engaging short text, "
            "and polish drafts with vivid, natural phrasing."
        ),
    ),
}

PersonaId = Literal["assistant", "coder", "tutor", "creative"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LocalAI Chat"
    app_env: str = "development"

    # Local llama-server connection
    llama_server_url: str = "http://127.0.0.1:8081"
    auto_start_llama_server: bool = True
    llama_server_bin: str = "bin/llama/llama-server"
    llama_model_preset: str = "qwen3-0.6b-q5"
    llama_model_path: str = ""

    # Web Search grounding (100% free, zero API keys)
    enable_web_search: bool = True
    web_search_max_results: int = 4
    web_search_timeout_seconds: float = 6.0

    # Hardware tuning for Oracle Cloud Free Tier (1 GB RAM, 1 OCPU)
    llama_ctx_size: int = 2048
    llama_threads: int = 2
    llama_parallel: int = 1
    llama_cache_type: str = "q8_0"

    # Generation & safety limits
    max_user_message_chars: int = 1500
    max_history_messages: int = 12
    max_output_tokens: int = 512
    max_thinking_output_tokens: int = 1024
    default_temperature: float = 0.6
    default_top_p: float = 0.9
    default_repeat_penalty: float = 1.1
    generation_timeout_seconds: int = 180

    # Rate limiting & queue protection
    rate_limit_requests: int = 15
    rate_limit_window_seconds: int = 60
    max_concurrent_generations: int = 1
    max_queue_size: int = 5

    @property
    def base_dir(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @property
    def active_preset(self) -> ModelPreset:
        return MODEL_PRESETS.get(self.llama_model_preset, MODEL_PRESETS["qwen3-0.6b-q5"])

    @property
    def resolved_model_path(self) -> Path:
        if self.llama_model_path.strip():
            path = Path(self.llama_model_path)
            return path if path.is_absolute() else self.base_dir / path
        return self.base_dir / "models" / self.active_preset.hf_filename

    @property
    def resolved_llama_bin(self) -> Path:
        raw = Path(self.llama_server_bin)
        candidate = raw if raw.is_absolute() else self.base_dir / raw
        if os.name == "nt" and candidate.suffix.lower() != ".exe":
            exe_candidate = candidate.with_suffix(".exe")
            if exe_candidate.exists() or not candidate.exists():
                return exe_candidate
        return candidate


@lru_cache
def get_settings() -> Settings:
    return Settings()
