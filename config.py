"""Runtime configuration and team identity settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


def _load_dotenv() -> None:
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


_load_dotenv()


DEFAULT_MODELS: Dict[str, str] = {
    "gemini": "gemini-3.8-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "deepseek": "deepseek-chat",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "google/gemini-2.5-flash",
    "ollama": "llama3",
    "fallback": "template-grounded-v1",
}

PROVIDER_ENV_KEYS: Dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_API_KEY"),
    "openai": ("OPENAI_API_KEY", "LLM_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY", "LLM_API_KEY"),
    "deepseek": ("DEEPSEEK_API_KEY", "LLM_API_KEY"),
    "groq": ("GROQ_API_KEY", "LLM_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY", "LLM_API_KEY"),
}


@dataclass(frozen=True)
class BotConfig:
    team_name: str = field(default_factory=lambda: os.getenv("TEAM_NAME", "Sajal Studio"))
    team_members: List[str] = field(
        default_factory=lambda: [
            m.strip()
            for m in os.getenv("TEAM_MEMBERS", "Sajal Kumar Baranwal").split(",")
            if m.strip()
        ]
    )
    contact_email: str = field(
        default_factory=lambda: os.getenv("CONTACT_EMAIL", "sajalkumarbaranwal13@gmail.com")
    )
    version: str = field(default_factory=lambda: os.getenv("BOT_VERSION", "1.0.0"))
    submitted_at: str = field(
        default_factory=lambda: os.getenv("SUBMITTED_AT", "2026-12-23T12:10:00Z")
    )

    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "").strip())
    llm_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "18"))
    )
    ollama_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    )

    max_actions_per_tick: int = 20
    max_auto_reply_attempts: int = 1
    max_unanswered_nudges: int = 3
    max_turn_depth: int = 6

    approach_summary: str = (
        "4-context routed composer with natural Hindi-English code-mixing, "
        "concise airline-style clarity, grounding checks, and stateful multi-turn routing"
    )

    @property
    def active_model(self) -> str:
        return self.llm_model or DEFAULT_MODELS.get(self.llm_provider, DEFAULT_MODELS["fallback"])

    def api_key_for(self, provider: str) -> str:
        for env_var in PROVIDER_ENV_KEYS.get(provider, ("LLM_API_KEY",)):
            value = os.getenv(env_var, "").strip()
            if value:
                return value
        return ""

    @property
    def effective_provider(self) -> str:
        if self.llm_provider in {"ollama", "fallback"}:
            return self.llm_provider
        return self.llm_provider if self.api_key_for(self.llm_provider) else "fallback"


CONFIG = BotConfig()
