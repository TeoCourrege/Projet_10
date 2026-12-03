"""API REST de l'assistant SportSee.

Lancement : uvicorn api.main:app --reload   → documentation interactive sur http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Literal

import logfire
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import get_settings  # noqa: E402
from rag.observability import setup_observability  # noqa: E402
from rag.schemas import RAGResponse, RetrievedChunk  # noqa: E402
from rag.service import ask, get_system  # noqa: E402

setup_observability("sportsee-api")
logger = logging.getLogger("api")

app = FastAPI(
    title="SportSee — Assistant d'analyse NBA",
    version="2.0.0",
    description="RAG sur les discussions Reddit + Tool SQL sur les statistiques NBA 2024-25.",
)
logfire.instrument_fastapi(app)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, examples=["Qui a le meilleur % à 3 points (min. 300 tentatives) ?"])
    system: Literal["agent", "baseline"] = Field("agent", description="agent = RAG + SQL ; baseline = prototype")
    k: int = Field(5, ge=1, le=20, description="Nombre de passages récupérés")


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    k: int = Field(5, ge=1, le=20)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    mistral_key: bool
    vector_index: bool
    database: bool


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
def health() -> HealthResponse:
    settings = get_settings()
    checks = {
        "mistral_key": settings.mistral_api_key is not None,
        "vector_index": (settings.vector_dir / "faiss_index.idx").exists(),
        "database": settings.database_path.exists(),
    }
    return HealthResponse(status="ok" if all(checks.values()) else "degraded", **checks)


@app.post("/ask", response_model=RAGResponse, tags=["assistant"])
def ask_endpoint(payload: AskRequest) -> RAGResponse:
    response = ask(payload.question, system=payload.system, k=payload.k)
    if response.error:
        raise HTTPException(status_code=502, detail=response.error)
    return response


@app.post("/search", response_model=list[RetrievedChunk], tags=["assistant"])
def search_endpoint(payload: SearchRequest) -> list[RetrievedChunk]:
    store = get_system("agent").store
    if store is None:
        raise HTTPException(status_code=503, detail="Index vectoriel absent : lancez scripts/build_index.py")
    return store.search(payload.query, k=payload.k)
