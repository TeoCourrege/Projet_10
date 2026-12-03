"""Agent SportSee (mesure APRÈS) : Pydantic AI + deux tools.

- `search_reports` : recherche sémantique dans les fils Reddit nettoyés (FAISS v2) ;
- `query_nba_stats` : Tool LangChain SQL sur la base des statistiques.

Le LLM choisit lui-même le(s) tool(s) : les questions chiffrées partent vers le SQL,
les questions d'opinion / de contexte vers les rapports, les questions mixtes vers les deux.
La sortie est un `AgentAnswer` validé, puis contrôlé par `_check_grounding` : un chiffre
cité qui n'apparaît dans aucun résultat de tool déclenche une nouvelle tentative.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from functools import cached_property

import logfire
from pydantic_ai import Agent, ModelRetry, RunContext

from .config import get_settings
from .llm import pydantic_ai_model
from .schemas import AgentAnswer, RAGRequest, RAGResponse
from .sql_tool import NBASQLTool
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

INSTRUCTIONS = """Tu es l'assistant d'analyse de performance de SportSee, au service des entraîneurs,
analystes et préparateurs physiques. Réponds en français, de façon factuelle et concise.

Données disponibles :
1. `query_nba_stats` : base SQL des statistiques individuelles de la saison régulière NBA 2024-25
   (totaux par joueur et par équipe : points, tirs, rebonds, passes, pourcentages, ratings…).
   Pas de données match par match, pas de domicile/extérieur, pas de playoffs, pas d'autres saisons.
2. `search_reports` : fils de discussion Reddit r/nba (playoffs 2025) — opinions, débats, analyses de fans.

Règles :
- Toute question chiffrée (classement, moyenne, pourcentage, comparaison) → appelle `query_nba_stats`.
- Question d'opinion, de perception, de contexte ou de débat → appelle `search_reports`.
- Question mixte → appelle les deux, puis croise les informations en distinguant faits chiffrés et opinions.
- N'invente JAMAIS un chiffre : chaque chiffre de ta réponse doit provenir d'un résultat de tool.
- Si les données ne permettent pas de répondre (ex. 5 derniers matchs, domicile/extérieur),
  mets answerable=false, explique pourquoi et indique ce qui est disponible à la place.
- `sources` : liste les tables SQL ou fichiers Reddit effectivement utilisés.
"""

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass
class AgentDeps:
    store: VectorStore | None
    sql: NBASQLTool | None
    k: int = 5
    contexts: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    sql_queries: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


def _significant_numbers(text: str) -> set[str]:
    """Chiffres à vérifier : décimaux et entiers ≥ 100 (on ignore « top 5 », « 3 points »…)."""
    found = set()
    for raw in _NUMBER.findall(text):
        value = raw.replace(",", ".")
        if "." in value or int(value) >= 100:
            found.add(value.rstrip("0").rstrip(".") if "." in value else value)
    return found - {"2024", "2025", "2024-25"}


def build_agent(model=None) -> Agent[AgentDeps, AgentAnswer]:
    agent = Agent(
        model or pydantic_ai_model(),
        deps_type=AgentDeps,
        output_type=AgentAnswer,
        instructions=INSTRUCTIONS,
        retries=2,
        name="sportsee_agent",
    )

    @agent.tool
    def search_reports(ctx: RunContext[AgentDeps], query: str) -> str:
        """Recherche sémantique dans les discussions Reddit r/nba (opinions, contexte, débats).

        Args:
            query: la recherche, reformulée avec les mots-clés importants.
        """
        deps = ctx.deps
        deps.tools_used.append("search_reports")
        if deps.store is None:
            return "Index des rapports indisponible."
        results = deps.store.search(query, k=deps.k)
        if not results:
            return "Aucun passage pertinent."
        deps.contexts.extend(r.text for r in results)
        deps.sources.extend(r.source for r in results)
        return "\n\n".join(f"[{r.source} | {r.title or ''} | score {r.score:.2f}]\n{r.text}" for r in results)

    @agent.tool
    def query_nba_stats(ctx: RunContext[AgentDeps], question: str) -> str:
        """Interroge la base SQL des statistiques NBA 2024-25 pour toute question chiffrée.

        Args:
            question: la question chiffrée, en langage naturel, précise et autonome.
        """
        deps = ctx.deps
        deps.tools_used.append("query_nba_stats")
        if deps.sql is None:
            return "Base de statistiques indisponible."
        result = deps.sql.run(question)
        context = result.as_context()
        deps.contexts.append(context)
        if result.sql:
            deps.sql_queries.append(result.sql)
            deps.sources.append("base SQL : player_season_stats")
        return context

    @agent.output_validator
    def _check_grounding(ctx: RunContext[AgentDeps], output: AgentAnswer) -> AgentAnswer:
        prompt = ctx.prompt if isinstance(ctx.prompt, str) else ""
        evidence_numbers = _significant_numbers(" ".join(ctx.deps.contexts) + " " + prompt)
        unsupported = _significant_numbers(output.answer) - evidence_numbers
        if output.answerable and unsupported:
            if not ctx.deps.contexts:
                raise ModelRetry("Ta réponse contient des chiffres sans avoir appelé de tool : appelle query_nba_stats.")
            if ctx.retry < 1:
                raise ModelRetry(
                    f"Les chiffres {sorted(unsupported)} n'apparaissent dans aucun résultat de tool. "
                    "Utilise uniquement les valeurs renvoyées (ou demande le calcul à query_nba_stats)."
                )
            logger.warning("Chiffres non retrouvés dans les contextes : %s", sorted(unsupported))
        return output

    return agent


class SportSeeAgent:
    name = "agent"

    def __init__(self, model=None):
        self._model = model

    @cached_property
    def agent(self) -> Agent[AgentDeps, AgentAnswer]:
        return build_agent(self._model)

    @cached_property
    def store(self) -> VectorStore | None:
        try:
            return VectorStore.load(get_settings().vector_dir)
        except FileNotFoundError:
            logger.exception("Index v2 absent : l'agent fonctionnera sans search_reports")
            return None

    @cached_property
    def sql(self) -> NBASQLTool | None:
        try:
            return NBASQLTool()
        except FileNotFoundError:
            logger.exception("Base SQL absente : l'agent fonctionnera sans query_nba_stats")
            return None

    def answer(self, question: str, k: int | None = None) -> RAGResponse:
        request = RAGRequest(question=question, k=k or get_settings().search_k)
        deps = AgentDeps(store=self.store, sql=self.sql, k=request.k)
        start = time.perf_counter()
        with logfire.span("agent sportsee", question=request.question):
            result = self.agent.run_sync(request.question, deps=deps)
        output = result.output
        return RAGResponse(
            system="agent",
            question=request.question,
            answer=output.answer,
            answerable=output.answerable,
            contexts=deps.contexts,
            sources=list(dict.fromkeys(output.sources or deps.sources)),
            tools_used=list(dict.fromkeys(deps.tools_used)),
            sql_queries=deps.sql_queries,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
