"""Settings loaded from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # LLM: any OpenAI-compatible endpoint (Qwen on DashScope, DeepSeek, OpenAI, vLLM, Ollama, a gateway).
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://api.openai.com/v1"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0")))

    # Embeddings: "fastembed" (local ONNX model), "openai" (same endpoint as the LLM) or "hash" (offline, tests).
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "fastembed"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))

    # Vector store: Qdrant in local (embedded) mode by default; set QDRANT_URL to use a server.
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL"))
    qdrant_path: str = field(default_factory=lambda: _env("QDRANT_PATH", str(ROOT / ".qdrant")))

    # Core banking: "inproc" runs the mock legacy system inside this process.
    core_base_url: str = field(default_factory=lambda: _env("CORE_BASE_URL", "inproc"))
    core_api_key: str = field(default_factory=lambda: _env("CORE_API_KEY", "local-core-key"))

    policies_dir: Path = ROOT / "data" / "policies"
    seed_file: Path = ROOT / "data" / "core" / "seed.json"
    memory_db: str = field(default_factory=lambda: _env("MEMORY_DB", str(ROOT / ".memory" / "cases.db")))
    trace_dir: str = field(default_factory=lambda: _env("TRACE_DIR", str(ROOT / "runs")))

    max_tool_rounds: int = 8
    max_self_corrections: int = 2

    # Fixed "today" makes evaluation runs reproducible; empty means the real date.
    today_override: str = field(default_factory=lambda: _env("TODAY"))

    def today(self) -> date:
        return date.fromisoformat(self.today_override) if self.today_override else date.today()


def get_settings() -> Settings:
    return Settings()
