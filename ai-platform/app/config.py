"""Centralised configuration loaded from environment / .env file."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings — values come from env vars or .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ── Ollama (matched from AIPlanner) ─────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"

    # ── PostgreSQL (matched from AIPlanner: factorydb) ────────
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "factorydb"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"

    # ── Qdrant ────────────────────────────────────────────────
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "documents"
    qdrant_api_key: str = ""

    # ── HuggingFace ───────────────────────────────────────────
    huggingface_api_key: str = ""
    huggingface_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ── LangSmith ─────────────────────────────────────────────
    langchain_tracing_v2: bool = True
    langchain_api_key: str = ""
    langchain_project: str = "ai-platform"
    langchain_endpoint: str = "https://api.smith.langchain.com"

    # ── SingleStore ───────────────────────────────────────────
    singlestore_host: str = "localhost"
    singlestore_port: int = 3306
    singlestore_db: str = "ai_platform"
    singlestore_user: str = "root"
    singlestore_password: str = ""

    # ── RAGAS ─────────────────────────────────────────────────
    ragas_enabled: bool = True

    # ── API ───────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True

    # ── Chunking ──────────────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # ── Derived helpers ───────────────────────────────────────
    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_async_dsn(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def singlestore_dsn(self) -> str:
        return (
            f"mysql+pymysql://{self.singlestore_user}:{self.singlestore_password}"
            f"@{self.singlestore_host}:{self.singlestore_port}/{self.singlestore_db}"
        )


settings = Settings()
