"""Enrichissement des documents par un agent Pydantic AI.

Pour chaque fil Reddit nettoyé, un LLM extrait des métadonnées *typées*
(titre, date, équipes, joueurs, sujet). La sortie est contrainte par le schéma
`PostMetadata` : Pydantic AI redemande au modèle de corriger sa réponse si elle
ne valide pas (codes équipe inconnus filtrés, champs obligatoires, longueurs).
Ces métadonnées sont ajoutées aux chunks (titre préfixé à l'embedding) et
stockées dans la table `reports`.
"""
from __future__ import annotations

import logging
import re

from pydantic_ai import Agent

from .llm import pydantic_ai_model
from .schemas import CleanDocument, PostMetadata

logger = logging.getLogger(__name__)

_INSTRUCTIONS = """Tu analyses un fil de discussion Reddit r/nba (texte OCR, possiblement bruité).
Extrais :
- title : le titre exact du post (première phrase du fil) ;
- posted_on : la date de capture JJ/MM/AAAA si elle apparaît, sinon null ;
- teams_mentioned : les franchises NBA citées, en codes officiels à 3 lettres (NYK, IND, OKC…) ;
- players_mentioned : les joueurs cités (nom complet si identifiable) ;
- topic : le sujet principal du fil en une phrase, en français.
N'invente rien qui ne figure pas dans le texte."""


def build_enrichment_agent(model=None) -> Agent[None, PostMetadata]:
    return Agent(
        model or pydantic_ai_model(),
        output_type=PostMetadata,
        instructions=_INSTRUCTIONS,
        retries=2,
        name="enrichissement_reddit",
    )


def fallback_metadata(doc: CleanDocument, raw_text: str = "") -> PostMetadata:
    """Métadonnées minimales sans LLM (option --no-enrich ou échec de l'agent)."""
    title = doc.text.split("\n\n", 1)[0][:300]
    date = re.search(r"\d{2}/\d{2}/\d{4}", raw_text)
    return PostMetadata(title=title, posted_on=date.group(0) if date else None, topic=title)


def enrich_documents(
    docs: list[CleanDocument], raw_texts: dict[str, str], use_llm: bool = True
) -> list[CleanDocument]:
    agent = build_enrichment_agent() if use_llm else None
    enriched = []
    for doc in docs:
        raw = raw_texts.get(doc.doc_id, "")
        meta = None
        if agent is not None:
            try:
                # Le début du fil (post + premiers commentaires) suffit et limite le coût.
                meta = agent.run_sync(f"Date de capture brute : {raw[:40]}\n\n{doc.text[:6000]}").output
            except Exception:
                logger.exception("Enrichissement LLM échoué pour %s, repli heuristique", doc.source)
        meta = meta or fallback_metadata(doc, raw)
        logger.info(
            "Métadonnées %s : %s | équipes=%s | joueurs=%d",
            doc.source, meta.title[:60], meta.teams_mentioned, len(meta.players_mentioned),
        )
        enriched.append(doc.model_copy(update={"metadata": meta}))
    return enriched
