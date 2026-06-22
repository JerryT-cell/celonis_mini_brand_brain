"""
Application configuration.

Central, typed settings for the Brand Brain. Values are read from the
environment (and a local ``.env`` file) so that secrets like the OpenAI API
key never live in source control. Everything model- or retrieval-related is
overridable via environment variables, which keeps the code free of magic
constants and makes the app easy to tune per deployment.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root, resolved relative to this file so paths work regardless of the
# current working directory the app is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Strongly-typed application settings.

    Loaded once and cached via :func:`get_settings`. Field values fall back to
    sensible defaults, but anything can be overridden through the environment
    or the ``.env`` file.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Provider credentials -------------------------------------------------
    openai_api_key: str = Field(
        default="",
        validation_alias="OPENAI_API_KEY",
        description="OpenAI API key used for both embeddings and chat completions.",
    )

    # --- Model configuration --------------------------------------------------
    chat_model: str = Field(
        default="gpt-4.1",
        validation_alias="CHAT_MODEL",
        description="OpenAI chat model used for grounded answer generation.",
    )
    chat_temperature: float = Field(
        default=0.0,
        validation_alias="CHAT_TEMPERATURE",
        description="Sampling temperature. 0.0 keeps answers deterministic and on-brand.",
    )
    max_tokens: int = Field(
        default=1024,
        validation_alias="MAX_TOKENS",
        description="Maximum number of tokens in a generated answer.",
    )
    rewrite_model: str = Field(
        default="gpt-4o-mini",
        validation_alias="REWRITE_MODEL",
        description="Fast, cheap OpenAI model used only to rewrite queries before retrieval.",
    )
    rewrite_max_tokens: int = Field(
        default=256,
        validation_alias="REWRITE_MAX_TOKENS",
        description="Maximum tokens for a rewritten query (rewrites are short).",
    )

    # --- Embedding configuration ---------------------------------------------
    openai_embedding_model: str = Field(
        default="text-embedding-3-large",
        validation_alias="EMBEDDING_MODEL",
        description="OpenAI embedding model used to vectorise brand chunks.",
    )

    # --- Retrieval configuration ---------------------------------------------
    top_k: int = Field(
        default=5,
        validation_alias="TOP_K",
        description="Number of chunks retrieved per query.",
    )
    min_relevance: float = Field(
        default=0.2,
        validation_alias="MIN_RELEVANCE",
        description=(
            "Minimum relevance score (0-1) the best chunk must reach for the "
            "query to be considered answerable. Below this, the system declines "
            "rather than answering from irrelevant material."
        ),
    )
    chunk_size: int = Field(
        default=500,
        validation_alias="CHUNK_SIZE",
        description="Target maximum chunk size (characters) during ingestion.",
    )
    chunk_overlap: int = Field(
        default=50,
        validation_alias="CHUNK_OVERLAP",
        description="Character overlap between adjacent chunks.",
    )

    # --- Storage / paths ------------------------------------------------------
    docs_dir: Path = Field(
        default=PROJECT_ROOT / "brand_docs",
        validation_alias="DOCS_DIR",
        description="Directory holding the source brand markdown documents.",
    )
    persist_dir: Path = Field(
        default=PROJECT_ROOT / "chroma_db",
        validation_alias="PERSIST_DIR",
        description="Directory where the Chroma vector store is persisted.",
    )
    collection_name: str = Field(
        default="brand_brain",
        validation_alias="COLLECTION_NAME",
        description="Name of the Chroma collection.",
    )

    def require_api_key(self) -> str:
        """Return the OpenAI API key, raising a clear error if it is missing."""
        if not self.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your "
                "OpenAI API key, or export OPENAI_API_KEY in your shell."
            )
        return self.openai_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings (instantiated once per process)."""
    return Settings()
