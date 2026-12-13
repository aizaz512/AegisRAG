from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central application configuration loaded from environment variables."""

    # Application
    app_name: str = "AegisRAG"
    app_version: str = "0.4.0"

        # API security
    api_token: str = Field(
        default="",
        validation_alias="AEGIS_API_TOKEN",
        repr=False,
    )

    # Google Gemini
    google_api_key: str = Field(
        default="",
        validation_alias="GOOGLE_API_KEY",
        repr=False,
    )

    gemini_model: str = Field(
        default="gemini-3.8-flash",
        validation_alias="GEMINI_MODEL",
    )

    gemini_temperature: float = Field(
        default=0.2,
        validation_alias="GEMINI_TEMPERATURE",
        ge=0.0,
        le=2.0,
    )

    gemini_max_output_tokens: int = Field(
        default=2048,
        validation_alias="GEMINI_MAX_OUTPUT_TOKENS",
        ge=128,
        le=8192,
    )

    # Hugging Face embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        validation_alias="AEGIS_EMBEDDING_MODEL",
    )

    # ChromaDB
    chroma_collection: str = Field(
        default="aegis_knowledge",
        validation_alias="AEGIS_CHROMA_COLLECTION",
    )

    chroma_path: str = "storage/chroma"

    # Document processing
    chunk_size: int = Field(
        default=800,
        validation_alias="AEGIS_CHUNK_SIZE",
        ge=100,
        le=4000,
    )

    chunk_overlap: int = Field(
        default=120,
        validation_alias="AEGIS_CHUNK_OVERLAP",
        ge=0,
        le=1000,
    )

    max_upload_mb: int = Field(
        default=20,
        validation_alias="AEGIS_MAX_UPLOAD_MB",
        ge=1,
        le=100,
    )

    # Retrieval
    top_k: int = Field(
        default=5,
        validation_alias="AEGIS_TOP_K",
        ge=1,
        le=20,
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def chroma_directory(self) -> Path:
        path = Path(self.chroma_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        path.mkdir(parents=True, exist_ok=True)

        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()