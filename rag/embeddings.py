"""Embeddings Mistral par lots, avec reprise sur erreur et validation stricte.

Différence clé avec le prototype : un lot en échec n'est plus remplacé par des
vecteurs nuls (qui polluaient silencieusement l'index) ; on réessaie avec un
délai croissant puis on lève une erreur explicite.
"""
from __future__ import annotations

import logging
import time

import logfire
import numpy as np

from .config import get_settings
from .llm import mistral_client

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    pass


def _embed_batch(texts: list[str], model: str, max_retries: int = 5) -> list[list[float]]:
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            response = mistral_client().embeddings.create(model=model, inputs=texts)
            return [item.embedding for item in response.data]
        except Exception as exc:  # erreurs réseau / 429 / 5xx
            if attempt == max_retries:
                raise EmbeddingError(f"Échec embeddings après {max_retries} tentatives : {exc}") from exc
            logger.warning("Embeddings : tentative %d échouée (%s), nouvel essai dans %.0fs", attempt, exc, delay)
            time.sleep(delay)
            delay *= 2
    raise AssertionError("inaccessible")


def embed_texts(texts: list[str], batch_size: int | None = None) -> np.ndarray:
    settings = get_settings()
    batch_size = batch_size or settings.embedding_batch_size
    vectors: list[list[float]] = []
    with logfire.span("embeddings", n_texts=len(texts), model=settings.embedding_model):
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(_embed_batch(batch, settings.embedding_model))
            logger.debug("Lot d'embeddings %d-%d OK", start, start + len(batch))

    array = np.asarray(vectors, dtype="float32")
    if array.ndim != 2 or array.shape[0] != len(texts):
        raise EmbeddingError(f"Forme inattendue {array.shape} pour {len(texts)} textes")
    if not np.isfinite(array).all() or (np.linalg.norm(array, axis=1) == 0).any():
        raise EmbeddingError("Vecteurs nuls ou non finis détectés")
    return array
