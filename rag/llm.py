"""Fabriques des clients Mistral (SDK natif, Pydantic AI, LangChain)."""
from __future__ import annotations

from functools import lru_cache

from mistralai.client import Mistral
from pydantic_ai.models.mistral import MistralModel
from pydantic_ai.providers.mistral import MistralProvider

from .config import get_settings


@lru_cache(maxsize=1)
def mistral_client() -> Mistral:
    return Mistral(api_key=get_settings().require_mistral_key())


def pydantic_ai_model(model_name: str | None = None) -> MistralModel:
    settings = get_settings()
    return MistralModel(
        model_name or settings.chat_model,
        provider=MistralProvider(api_key=settings.require_mistral_key()),
    )


def langchain_chat(model_name: str | None = None, temperature: float = 0.0):
    from langchain_mistralai import ChatMistralAI

    settings = get_settings()
    return ChatMistralAI(
        model=model_name or settings.chat_model,
        api_key=settings.require_mistral_key(),
        temperature=temperature,
        max_retries=5,
    )
