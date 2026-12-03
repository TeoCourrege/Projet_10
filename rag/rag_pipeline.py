"""Chaîne RAG « baseline » : reproduction fidèle du prototype (mesure AVANT).

Mêmes choix que MistralChat.py d'origine : index FAISS du prototype (PDF + Excel aplati
en texte), k=5, prompt « animer le débat », mistral-small, température 0.1, un seul
message utilisateur. Seuls l'instrumentation et le format de sortie (RAGResponse) changent,
pour pouvoir l'évaluer avec exactement le même protocole que l'agent.
"""
from __future__ import annotations

import logging
import time
from functools import cached_property

import logfire

from .config import get_settings
from .llm import mistral_client
from .schemas import RAGRequest, RAGResponse
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

PROTOTYPE_PROMPT = """Tu es 'NBA Analyst AI', un assistant expert sur la ligue de basketball NBA.
Ta mission est de répondre aux questions des fans en animant le débat.

---
{context_str}
---

QUESTION DU FAN:
{question}

RÉPONSE DE L'ANALYSTE NBA:"""


class BaselineRAG:
    name = "baseline"

    @cached_property
    def store(self) -> VectorStore:
        return VectorStore.load(get_settings().legacy_vector_dir)

    def answer(self, question: str, k: int | None = None) -> RAGResponse:
        settings = get_settings()
        request = RAGRequest(question=question, k=k or settings.search_k)
        start = time.perf_counter()
        with logfire.span("rag baseline", question=request.question):
            results = self.store.search(request.question, k=request.k)
            context_str = "\n\n---\n\n".join(
                f"Source: {r.source} (Score: {r.score * 100:.1f}%)\nContenu: {r.text}" for r in results
            ) or "Aucune information pertinente trouvée dans la base de connaissances pour cette question."
            with logfire.span("génération mistral", model=settings.chat_model):
                response = mistral_client().chat.complete(
                    model=settings.chat_model,
                    messages=[{"role": "user", "content": PROTOTYPE_PROMPT.format(
                        context_str=context_str, question=request.question)}],
                    temperature=0.1,
                )
            answer = response.choices[0].message.content or ""
        return RAGResponse(
            system="baseline",
            question=request.question,
            answer=answer if isinstance(answer, str) else str(answer),
            contexts=[r.text for r in results],
            sources=list(dict.fromkeys(r.source for r in results)),
            tools_used=["vector_search"],
            latency_ms=(time.perf_counter() - start) * 1000,
        )
