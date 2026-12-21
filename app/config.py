from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central application configuration loaded from environment variables."""

    app_name: str = "AegisRAG"
    app_version: str = "0.7.0"
    environment: str = Field(default="development", validation_alias="AEGIS_ENV")
    auth_mode: str = Field(default="local", validation_alias="AEGIS_AUTH_MODE")

    # Local development uses a shared token. Production uses Supabase user JWTs.
    api_token: str = Field(default="", validation_alias="AEGIS_API_TOKEN", repr=False)
    supabase_url: str = Field(default="", validation_alias="SUPABASE_URL", repr=False)
    supabase_publishable_key: str = Field(
        default="", validation_alias="SUPABASE_PUBLISHABLE_KEY", repr=False
    )
    database_url: str = Field(default="", validation_alias="DATABASE_URL", repr=False)

    google_api_key: str = Field(default="", validation_alias="GOOGLE_API_KEY", repr=False)
    gemini_model: str = Field(default="gemini-3.5-flash-lite", validation_alias="GEMINI_MODEL")
    gemini_temperature: float = Field(
        default=0.2, validation_alias="GEMINI_TEMPERATURE", ge=0.0, le=2.0
    )
    gemini_max_output_tokens: int = Field(
        default=2048, validation_alias="GEMINI_MAX_OUTPUT_TOKENS", ge=128, le=8192
    )

    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        validation_alias="AEGIS_EMBEDDING_MODEL",
    )
    chroma_collection: str = Field(
        default="aegis_knowledge", validation_alias="AEGIS_CHROMA_COLLECTION"
    )
    chroma_path: str = Field(
        default="storage/chroma", validation_alias="AEGIS_CHROMA_PATH"
    )

    chunk_size: int = Field(default=800, validation_alias="AEGIS_CHUNK_SIZE", ge=100, le=4000)
    chunk_overlap: int = Field(default=120, validation_alias="AEGIS_CHUNK_OVERLAP", ge=0, le=1000)
    max_upload_mb: int = Field(default=20, validation_alias="AEGIS_MAX_UPLOAD_MB", ge=1, le=100)
    max_documents_per_user: int = Field(
        default=10, validation_alias="AEGIS_MAX_DOCUMENTS_PER_USER", ge=1, le=100
    )
    max_chunks_per_user: int = Field(
        default=2000, validation_alias="AEGIS_MAX_CHUNKS_PER_USER", ge=1, le=100000
    )
    max_global_chunks: int = Field(
        default=20000, validation_alias="AEGIS_MAX_GLOBAL_CHUNKS", ge=100, le=1000000
    )
    request_body_max_mb: int = Field(
        default=22, validation_alias="AEGIS_REQUEST_BODY_MAX_MB", ge=1, le=120
    )
    top_k: int = Field(default=5, validation_alias="AEGIS_TOP_K", ge=1, le=20)
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        validation_alias="AEGIS_CORS_ORIGINS",
    )
    rate_limit_per_minute: int = Field(
        default=60, validation_alias="AEGIS_RATE_LIMIT_PER_MINUTE", ge=5, le=600
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip().rstrip("/")
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    @property
    def chroma_directory(self) -> Path:
        path = Path(self.chroma_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def database_sslmode(self) -> str | None:
        if not self.database_url:
            return None
        query = parse_qs(urlparse(self.database_url).query)
        return (query.get("sslmode") or [None])[0]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
