"""Extraction du texte des PDF Reddit (captures d'écran → OCR EasyOCR).

Les PDF n'ont aucune couche texte : on rend chaque page en image (PyMuPDF, x2) puis
on applique EasyOCR (fr + en). Le résultat brut est mis en cache dans
data/processed/raw/ car l'OCR prend plusieurs minutes sur CPU.

L'Excel n'est volontairement PAS extrait ici : les données chiffrées vont dans
la base SQL (scripts/load_excel_to_db.py) et sont interrogées par le Tool SQL.
"""
from __future__ import annotations

import logging
import pickle
from functools import lru_cache
from pathlib import Path

import logfire
import numpy as np

from .schemas import RawDocument

logger = logging.getLogger(__name__)


def _doc_id(path: Path) -> str:
    return path.stem.lower().replace(" ", "_")


@lru_cache(maxsize=1)
def _ocr_reader():
    import easyocr  # import paresseux : charge PyTorch, inutile hors indexation

    logger.info("Initialisation d'EasyOCR (fr, en)…")
    return easyocr.Reader(["fr", "en"], verbose=False)


def ocr_pdf(path: Path) -> RawDocument:
    import pymupdf

    reader = _ocr_reader()
    pages: list[str] = []
    with pymupdf.open(path) as pdf:
        for page in pdf:
            pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            pages.append("\n".join(text for _, text, _ in reader.readtext(img)))
        n_pages = len(pdf)
    return RawDocument(
        doc_id=_doc_id(path), source=path.name, text="\n".join(pages),
        extraction_method="ocr", n_pages=n_pages,
    )


def extract_pdfs(input_dir: Path, cache_dir: Path, force: bool = False) -> list[RawDocument]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    for path in sorted(input_dir.glob("*.pdf")):
        cache = cache_dir / f"{_doc_id(path)}.json"
        if cache.exists() and not force:
            docs.append(RawDocument.model_validate_json(cache.read_text(encoding="utf-8")))
            logger.info("OCR en cache : %s", path.name)
            continue
        with logfire.span("ocr {file}", file=path.name):
            doc = ocr_pdf(path)
        cache.write_text(doc.model_dump_json(), encoding="utf-8")
        logger.info("OCR terminé : %s (%d pages, %d caractères)", path.name, doc.n_pages, len(doc.text))
        docs.append(doc)
    return docs


def raw_documents_from_legacy_chunks(chunks_file: Path) -> list[RawDocument]:
    """Reconstruit le texte OCR des PDF à partir des chunks du prototype (évite de relancer l'OCR).

    Les chunks se chevauchent : on les recolle grâce à leur `start_index`.
    """
    with chunks_file.open("rb") as fh:
        legacy = pickle.load(fh)  # fichier produit par le prototype de l'équipe (source de confiance)
    by_source: dict[str, list[dict]] = {}
    for chunk in legacy:
        source = chunk["metadata"]["source"]
        if source.lower().endswith(".pdf"):
            by_source.setdefault(source, []).append(chunk)

    docs = []
    for source, chunks in sorted(by_source.items()):
        chunks.sort(key=lambda c: c["metadata"]["start_index"])
        text = ""
        for chunk in chunks:
            start = chunk["metadata"]["start_index"]
            text = text[:start] + chunk["text"] if start <= len(text) else f"{text}\n{chunk['text']}"
        docs.append(
            RawDocument(
                doc_id=_doc_id(Path(source)), source=source, text=text,
                extraction_method="ocr", n_pages=max(1, text.count("/2025 ")),
            )
        )
    logger.info("%d documents reconstruits depuis %s", len(docs), chunks_file)
    return docs
