"""Pipeline de préparation des données pour le RAG (remplace indexer.py).

  1. Extraction  : OCR des PDF Reddit (cache dans data/processed/raw/)
                   ou --reuse-legacy-ocr pour réutiliser le texte OCR du prototype.
  2. Nettoyage   : suppression de l'interface Reddit, des pubs, des compteurs → CleanDocument.
  3. Enrichissement : métadonnées typées par un agent Pydantic AI (--no-enrich pour s'en passer).
  4. Chunking    : découpage récursif, chunks validés (Chunk).
  5. Embeddings  : mistral-embed par lots, contrôles de cohérence.
  6. Index       : FAISS IndexFlatIP (cosinus) sauvegardé dans vector_db_v2/.
Produit aussi data/processed/documents.jsonl (lu par load_excel_to_db.py pour la table `reports`).

Usage :
    python scripts/build_index.py [--reuse-legacy-ocr] [--no-enrich] [--force-ocr] [--dry-run]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import logfire

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import get_settings  # noqa: E402
from rag.enrichment import enrich_documents  # noqa: E402
from rag.extraction import extract_pdfs, raw_documents_from_legacy_chunks  # noqa: E402
from rag.observability import setup_observability  # noqa: E402
from rag.preprocessing import chunk_documents, clean_document  # noqa: E402
from rag.vector_store import LEGACY_CHUNKS_FILE, VectorStore  # noqa: E402

logger = logging.getLogger("build_index")


def run(reuse_legacy_ocr: bool, enrich: bool, force_ocr: bool, dry_run: bool) -> None:
    settings = get_settings()
    with logfire.span("préparation des données RAG"):
        with logfire.span("1. extraction"):
            if reuse_legacy_ocr:
                raw_docs = raw_documents_from_legacy_chunks(settings.legacy_vector_dir / LEGACY_CHUNKS_FILE)
            else:
                raw_docs = extract_pdfs(settings.input_dir, settings.processed_dir / "raw", force=force_ocr)
        if not raw_docs:
            raise SystemExit(f"Aucun PDF trouvé dans {settings.input_dir}")

        with logfire.span("2. nettoyage"):
            clean_docs = [d for d in (clean_document(r) for r in raw_docs) if d is not None]

        with logfire.span("3. enrichissement", llm=enrich and not dry_run):
            clean_docs = enrich_documents(
                clean_docs, {r.doc_id: r.text for r in raw_docs}, use_llm=enrich and not dry_run
            )

        settings.processed_dir.mkdir(parents=True, exist_ok=True)
        documents_path = settings.processed_dir / "documents.jsonl"
        documents_path.write_text("\n".join(d.model_dump_json() for d in clean_docs) + "\n", encoding="utf-8")
        logger.info("Documents nettoyés écrits dans %s", documents_path)

        with logfire.span("4. chunking"):
            chunks = chunk_documents(clean_docs, settings.chunk_size, settings.chunk_overlap)

        if dry_run:
            logger.info("--dry-run : %d chunks prêts, embeddings et index non générés.", len(chunks))
            return

        with logfire.span("5-6. embeddings + index"):
            store = VectorStore.build(chunks)
            store.save(settings.vector_dir)
    logger.info("Indexation terminée : %d documents, %d chunks", len(clean_docs), len(chunks))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reuse-legacy-ocr", action="store_true",
                        help="Réutiliser le texte OCR contenu dans vector_db/ (évite EasyOCR/PyTorch)")
    parser.add_argument("--no-enrich", action="store_true", help="Ne pas appeler le LLM pour les métadonnées")
    parser.add_argument("--force-ocr", action="store_true", help="Ignorer le cache OCR")
    parser.add_argument("--dry-run", action="store_true", help="S'arrêter avant les appels API (embeddings)")
    args = parser.parse_args()

    setup_observability("build-index")
    run(args.reuse_legacy_ocr, not args.no_enrich, args.force_ocr, args.dry_run)


if __name__ == "__main__":
    main()
