from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """All configuration comes from environment variables (or a .env file)."""

    # Reads the repo-root .env first, then backend/.env (later files win).
    model_config = SettingsConfigDict(env_file=(BACKEND_DIR.parent / ".env", BACKEND_DIR / ".env"), extra="ignore")

    # Providers. "fake" runs fully offline (deterministic), used for tests and CI.
    llm_provider: Literal["fake", "openai", "anthropic"] = "fake"
    embedding_provider: Literal["fake", "openai"] = "fake"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    openai_chat_model: str = "gpt-4o-mini"
    anthropic_chat_model: str = "claude-haiku-5-5"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # Storage. "memory" needs no database; "pgvector" is the production setup.
    vector_store: Literal["memory", "pgvector"] = "memory"
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    # Retrieval.
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    candidate_multiplier: int = 4  # each retriever returns top_k * this before fusion

    # App.
    max_upload_mb: int = 10
    auto_ingest_samples: bool = True
    samples_dir: Path = BACKEND_DIR / "sample_docs"
    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
