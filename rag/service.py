"""Point d'accès unique aux deux systèmes (utilisé par l'API, l'UI et l'évaluation)."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

from .schemas import RAGResponse

logger = logging.getLogger(__name__)

SystemName = Literal["baseline", "agent"]


@lru_cache(maxsize=2)
def get_system(name: SystemName):
    if name == "baseline":
        from .rag_pipeline import BaselineRAG

        return BaselineRAG()
    from .agent import SportSeeAgent

    return SportSeeAgent()


def ask(question: str, system: SystemName = "agent", k: int | None = None) -> RAGResponse:
    """Pose une question ; les erreurs sont capturées dans `RAGResponse.error` (jamais d'exception muette)."""
    try:
        return get_system(system).answer(question, k=k)
    except Exception as exc:
        logger.exception("Échec du système %s pour la question : %s", system, question)
        return RAGResponse(system=system, question=question, answer="", answerable=False,
                           latency_ms=0, error=f"{type(exc).__name__}: {exc}")
