
from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from src.config import Settings

logger = logging.getLogger(__name__)


def get_openai_embeddings(config: Settings) -> Embeddings:
    """Build the OpenAI embeddings model from configuration."""
    from langchain_openai import OpenAIEmbeddings

    kwargs: dict = {"model": config.openai_embedding_model}
    if config.openai_api_key:
        kwargs["api_key"] = config.openai_api_key

    logger.info("Using OpenAI embeddings: %s", config.openai_embedding_model)
    return OpenAIEmbeddings(**kwargs)


def get_openai_chat_model(config: Settings) -> BaseChatModel:
    """Build the OpenAI chat model used for grounded answer generation."""
    from langchain_openai import ChatOpenAI

    kwargs: dict = {
        "model": config.chat_model,
        "temperature": config.chat_temperature,
        "max_tokens": config.max_tokens,
    }
    if config.openai_api_key:
        kwargs["api_key"] = config.openai_api_key

    logger.info("Using OpenAI chat model: %s", config.chat_model)
    return ChatOpenAI(**kwargs)


def get_openai_rewrite_model(config: Settings) -> BaseChatModel:
    """Build the small, cheap OpenAI model used for pre-retrieval query rewriting.

    Kept deterministic (temperature 0) and capped low — its only job is to emit
    a short, self-contained query, never to answer.
    """
    from langchain_openai import ChatOpenAI

    kwargs: dict = {
        "model": config.rewrite_model,
        "temperature": 0.0,
        "max_tokens": config.rewrite_max_tokens,
    }
    if config.openai_api_key:
        kwargs["api_key"] = config.openai_api_key

    logger.info("Using OpenAI query-rewrite model: %s", config.rewrite_model)
    return ChatOpenAI(**kwargs)
