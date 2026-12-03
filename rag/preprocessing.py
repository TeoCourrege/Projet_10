"""Nettoyage du texte OCR des fils Reddit et découpage en chunks validés.

Les PDF sont des captures d'écran de pages Reddit : l'OCR restitue, en plus des
commentaires, toute l'interface (menus, boutons, compteurs de votes, publicités,
URL de pied de page, en-têtes répétés à chaque page). Ce bruit dilue les embeddings
et fait remonter des chunks sans contenu : on le supprime ici, puis on reconstruit
un texte structuré « un commentaire = un paragraphe ».
"""
from __future__ import annotations

import logging
import re
from collections import Counter

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError

from .schemas import Chunk, CleanDocument, PostMetadata, RawDocument

logger = logging.getLogger(__name__)

_DATE_HEADER = re.compile(r"^\d{2}/\d{2}/\d{4}\s+\d{1,2}[.:]\d{2}$")
_PAGE_MARKER = re.compile(r"^\d{1,3}\s*/\s*\d{1,3}$")
_URL = re.compile(r"(https?[:;]|www[ .]|reddit\s?\.?\s?com)", re.I)
_TIME_MARKER = re.compile(
    r"^([~\-·•]?\s?\d{1,2}\s?(j|h|min|m)|i\s?l\s?y\s?a\s.*|il y a\s.*|modifié il y a.*)$", re.I
)
_BOILERPLATE = re.compile(
    r"^("
    r"accéder au contenu principal|rechercher dans r\S*|se connecter|"
    r"r\s?[/iIl1]\s?nba|partager|répondre|rejoindre la conversation|trier par|meilleurs|"
    r"rechercher des commentaires|comm\.? du( top)?( \d+\s?%)?|\d+\s?%|officiel|"
    r"\d+ réponses? supplémentaires?|voir plus de commentaires|plus de réponses|"
    r"en savoir plus|sponsorisé\(e\)|ya"
    r")$",
    re.I,
)
# Compteurs de votes / réponses : « 236 », « 1,3 k », « 0 11 ».
_COUNTER = re.compile(r"^[\d\s.,]+\s?k?$", re.I)


def _is_noise(line: str) -> bool:
    return (
        len(line) <= 2
        or bool(_BOILERPLATE.match(line))
        or bool(_COUNTER.match(line))
        or bool(_PAGE_MARKER.match(line))
    )


def clean_reddit_text(text: str) -> tuple[str, int]:
    """Retourne (texte nettoyé, nombre de lignes supprimées)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    repeated = {ln for ln, n in Counter(lines).items() if n >= 3 and len(ln) > 3}
    seen_repeated: set[str] = set()

    paragraphs: list[list[str]] = [[]]
    removed = 0
    skip_until_header = False
    skip_ad = 0
    title: str | None = None
    for line in lines:
        if skip_until_header:
            # Pied de page (URL + fragments de marge OCR) jusqu'à l'en-tête de la page suivante.
            removed += 1
            if _DATE_HEADER.match(line):
                skip_until_header = False
            continue
        if _URL.search(line) and "reddit" in line.lower().replace(" ", ""):
            skip_until_header = True
            removed += 1
            continue
        if line.lower().startswith("sponsoris"):
            # Bloc publicitaire : l'annonceur (1-3 lignes courtes avant) + le visuel jusqu'à la fin du bloc.
            while paragraphs[-1] and len(paragraphs[-1][-1]) < 25:
                paragraphs[-1].pop()
                removed += 1
            skip_ad = 30
            removed += 1
            continue
        if skip_ad:
            skip_ad -= 1
            removed += 1
            if line.lower() in {"rejoindre la conversation", "trier par"}:
                skip_ad = 0
            continue
        if _DATE_HEADER.match(line):
            removed += 1
            continue
        if _TIME_MARKER.match(line):
            # La ligne précédente est le pseudo de l'auteur : elle ouvre un nouveau commentaire.
            removed += 1
            current = paragraphs[-1]
            author = current.pop() if current and len(current[-1]) <= 30 else None
            paragraphs.append([f"{author.rstrip(' -.~')} :"] if author else [])
            continue
        if line in repeated:
            if line in seen_repeated:
                removed += 1
                continue
            seen_repeated.add(line)
        if line.lower() == "répondre":
            removed += 1
            paragraphs.append([])
            continue
        if _is_noise(line):
            removed += 1
            continue
        if _URL.search(line):
            removed += 1
            continue
        if title is None:
            # Le titre du post est répété en en-tête de chaque page capturée : on n'en garde qu'un.
            title = line
            repeated.add(line)
            seen_repeated.add(line)
        paragraphs[-1].append(line)

    blocks = [" ".join(p) for p in paragraphs if p]
    # Un commentaire réduit au pseudo (contenu entièrement filtré) n'apporte rien.
    blocks = [b for b in blocks if not re.fullmatch(r"\S+ :", b)]
    cleaned = "\n\n".join(re.sub(r"\s{2,}", " ", b).strip() for b in blocks)
    return cleaned, removed


def clean_document(raw: RawDocument, metadata: PostMetadata | None = None) -> CleanDocument | None:
    text, removed = clean_reddit_text(raw.text)
    try:
        doc = CleanDocument(
            doc_id=raw.doc_id, source=raw.source, text=text, removed_lines=removed, metadata=metadata
        )
    except ValidationError as exc:
        logger.error("Document rejeté après nettoyage : %s", raw.source, extra={"errors": str(exc)})
        return None
    ratio = len(text) / max(len(raw.text), 1)
    logger.info(
        "Nettoyage %s : %d → %d caractères (%.0f %% conservés), %d lignes supprimées",
        raw.source, len(raw.text), len(text), ratio * 100, removed,
    )
    return doc


def chunk_documents(docs: list[CleanDocument], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks: list[Chunk] = []
    rejected = 0
    for doc in docs:
        meta = doc.metadata
        for pos, piece in enumerate(splitter.create_documents([doc.text])):
            try:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}-{pos:03d}",
                        doc_id=doc.doc_id,
                        source=doc.source,
                        text=piece.page_content,
                        position=pos,
                        start_index=piece.metadata.get("start_index", 0),
                        title=meta.title if meta else None,
                        teams=meta.teams_mentioned if meta else [],
                        players=meta.players_mentioned if meta else [],
                    )
                )
            except ValidationError:
                rejected += 1
    logger.info("Chunking : %d chunks valides, %d rejetés (trop courts)", len(chunks), rejected)
    return chunks
