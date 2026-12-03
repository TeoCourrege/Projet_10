"""Index vectoriel FAISS (similarité cosinus) + persistance.

Deux formats sont lisibles :
- le nouvel index (`vector_db_v2/`) : chunks en JSON validés par `Chunk` ;
- l'index du prototype (`vector_db/`, chunks en pickle) — conservé pour la mesure « avant ».
"""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import faiss
import logfire
import numpy as np

from .embeddings import embed_texts
from .schemas import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

INDEX_FILE = "faiss_index.idx"
CHUNKS_FILE = "chunks.json"
LEGACY_CHUNKS_FILE = "document_chunks.pkl"


class VectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk]):
        if index.ntotal != len(chunks):
            raise ValueError(f"Index ({index.ntotal} vecteurs) et chunks ({len(chunks)}) désynchronisés")
        self.index = index
        self.chunks = chunks

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, chunks: list[Chunk]) -> "VectorStore":
        if not chunks:
            raise ValueError("Aucun chunk à indexer")
        vectors = embed_texts([c.text_for_embedding() for c in chunks])
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        logger.info("Index FAISS construit : %d vecteurs de dimension %d", index.ntotal, vectors.shape[1])
        return cls(index, chunks)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILE))
        payload = [c.model_dump() for c in self.chunks]
        (directory / CHUNKS_FILE).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        logger.info("Index sauvegardé dans %s", directory)

    # ------------------------------------------------------------------- load
    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        index_path = directory / INDEX_FILE
        if not index_path.exists():
            raise FileNotFoundError(
                f"Index introuvable dans {directory} : lancez `python scripts/build_index.py`."
            )
        index = faiss.read_index(str(index_path))
        if (directory / CHUNKS_FILE).exists():
            raw = json.loads((directory / CHUNKS_FILE).read_text(encoding="utf-8"))
            chunks = [Chunk.model_validate(c) for c in raw]
        else:
            chunks = cls._load_legacy_chunks(directory / LEGACY_CHUNKS_FILE)
        logger.info("Index chargé depuis %s : %d chunks", directory, len(chunks))
        return cls(index, chunks)

    @staticmethod
    def _load_legacy_chunks(path: Path) -> list[Chunk]:
        with path.open("rb") as fh:
            legacy = pickle.load(fh)  # fichier produit par le prototype de l'équipe (source de confiance)
        # model_construct : l'index « avant » est rejoué tel quel, sans les règles du nouveau pipeline.
        return [
            Chunk.model_construct(
                chunk_id=str(c["id"]),
                doc_id=c["metadata"].get("filename", "inconnu"),
                source=c["metadata"].get("source", "inconnu"),
                text=c["text"],
                position=c["metadata"].get("chunk_id_in_doc", 0),
                start_index=max(0, c["metadata"].get("start_index", 0)),
                title=None,
                teams=[],
                players=[],
            )
            for c in legacy
        ]

    # ----------------------------------------------------------------- search
    def search(self, query: str, k: int = 5, min_score: float | None = None) -> list[RetrievedChunk]:
        with logfire.span("retrieval faiss", query=query, k=k) as span:
            vector = embed_texts([query])
            faiss.normalize_L2(vector)
            scores, indices = self.index.search(vector, k)
            results = [
                RetrievedChunk(
                    text=self.chunks[i].text,
                    source=self.chunks[i].source,
                    title=self.chunks[i].title,
                    score=float(s),
                )
                for s, i in zip(scores[0], indices[0], strict=True)
                if i >= 0 and (min_score is None or s >= min_score)
            ]
            span.set_attribute("scores", [round(r.score, 3) for r in results])
            span.set_attribute("sources", [r.source for r in results])
        return results

    def search_by_vector(self, vector: np.ndarray, k: int) -> list[tuple[float, Chunk]]:
        """Recherche sans appel API (tests)."""
        vector = vector.astype("float32").reshape(1, -1)
        faiss.normalize_L2(vector)
        scores, indices = self.index.search(vector, k)
        return [(float(s), self.chunks[i]) for s, i in zip(scores[0], indices[0], strict=True) if i >= 0]
