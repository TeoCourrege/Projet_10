"""Tool LangChain SQL : question en langage naturel → requête SQL → résultats.

Chaîne : prompt (schéma documenté + exemples few-shot) → ChatMistralAI avec sortie
structurée `SQLGeneration` (Pydantic) → garde-fous → exécution en lecture seule →
`SQLResult`. En cas d'erreur SQLite, l'erreur est renvoyée une fois au LLM pour
correction (récupération itérative).

Sécurité (note de la doc LangChain sur l'exécution de SQL généré) :
  1. la base est ouverte en `mode=ro` : aucune écriture n'est physiquement possible ;
  2. `validate_sql` n'accepte qu'un seul SELECT/WITH sans mot-clé de modification ;
  3. un LIMIT est imposé pour borner le volume renvoyé au LLM.
"""
from __future__ import annotations

import logging
import re

import logfire
from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy import text

from .config import get_settings
from .llm import langchain_chat
from .schemas import SQLGeneration, SQLResult

logger = logging.getLogger(__name__)

MAX_ROWS = 50

SCHEMA_DOC = """Base SQLite, saison régulière NBA 2024-25 (une seule saison disponible : '2024-25').

VUE À PRIVILÉGIER — player_season_stats (une ligne par joueur, 569 joueurs) :
  player (nom complet, ex. 'Nikola Jokić', 'Jaren Jackson Jr.'), team_code (3 lettres), team_name, age,
  season, season_type ('regular'), gp (matchs joués), w, l (victoires/défaites de l'équipe quand il joue),
  min (MINUTES MOYENNES PAR MATCH),
  TOTAUX SAISON : pts, fgm, fga, three_pm (3 points réussis), three_pa (3 points tentés), ftm, fta,
                  oreb, dreb, reb, ast, tov, stl, blk, pf, dd2 (double-doubles), td3 (triple-doubles), poss,
  POURCENTAGES (échelle 0-100) : fg_pct, three_pct, ft_pct, efg_pct, ts_pct, usg_pct,
                  ast_pct, oreb_pct, dreb_pct, reb_pct,
  AUTRES : fp (fantasy points), plus_minus, off_rtg, def_rtg, net_rtg (pour 100 possessions),
           ast_to, ast_ratio, to_ratio, pace, pie (impact estimate).

TABLES :
  teams(code PK, name)            -- 30 franchises
  players(player_id PK, name, team_code FK, age)
  stats(player_id FK, season, season_type, <mêmes colonnes statistiques>)
  reports(report_id, source_file, title, posted_on, topic, teams_mentioned, players_mentioned, content)
  matches(match_id, season, game_date, home_team, away_team, home_score, away_score) -- VIDE

RÈGLES :
- Les statistiques sont des TOTAUX sur la saison : « par match » = total / gp (ROUND(x * 1.0 / gp, 1)).
- Il N'EXISTE PAS de données match par match, ni de split domicile/extérieur, ni de playoffs,
  ni d'autres saisons : pour ces questions, answerable=false.
- Pour un classement de pourcentage, filtrer un volume minimal (ex. three_pa >= 100, gp >= 20)
  pour éviter les joueurs à 1 tir sur 1.
- Noms de joueurs : utiliser LIKE avec une partie du nom SANS accent (ex. player LIKE '%Joki%').
- Une équipe = team_code ; pour un total d'équipe, SUM(...) GROUP BY team_code.
- Toujours sélectionner player/team_code en plus des valeurs, pour une réponse lisible.
- Une seule requête SELECT, pas de point-virgule, LIMIT raisonnable (≤ 20) sauf agrégat."""

_EXAMPLES: list[tuple[str, SQLGeneration]] = [
    (
        "Qui est le meilleur marqueur de la saison ?",
        SQLGeneration(
            answerable=True,
            explanation="Classement sur le total de points, avec la moyenne par match.",
            sql="SELECT player, team_code, pts, gp, ROUND(pts * 1.0 / gp, 1) AS pts_par_match FROM player_season_stats ORDER BY pts DESC LIMIT 1",
        ),
    ),
    (
        "Quel joueur a le meilleur pourcentage à 3 points ?",
        SQLGeneration(
            answerable=True,
            explanation="Classement du % à 3 points avec un volume minimal de tentatives.",
            sql="SELECT player, team_code, three_pct, three_pm, three_pa FROM player_season_stats WHERE three_pa >= 200 ORDER BY three_pct DESC LIMIT 5",
        ),
    ),
    (
        "Combien de passes décisives par match pour Trae Young ?",
        SQLGeneration(
            answerable=True,
            explanation="Total de passes divisé par le nombre de matchs joués.",
            sql="SELECT player, team_code, ast, gp, ROUND(ast * 1.0 / gp, 1) AS ast_par_match FROM player_season_stats WHERE player LIKE '%Trae Young%'",
        ),
    ),
    (
        "Quelles équipes ont pris le plus de rebonds au total ?",
        SQLGeneration(
            answerable=True,
            explanation="Somme des rebonds des joueurs par équipe.",
            sql="SELECT team_code, team_name, SUM(reb) AS total_rebonds FROM player_season_stats GROUP BY team_code, team_name ORDER BY total_rebonds DESC LIMIT 5",
        ),
    ),
    (
        "Compare Jokic et Embiid : points, rebonds et passes par match.",
        SQLGeneration(
            answerable=True,
            explanation="Moyennes par match des deux joueurs, recherche par nom partiel sans accent.",
            sql="SELECT player, team_code, gp, ROUND(pts * 1.0 / gp, 1) AS pts_pm, ROUND(reb * 1.0 / gp, 1) AS reb_pm, ROUND(ast * 1.0 / gp, 1) AS ast_pm FROM player_season_stats WHERE player LIKE '%Joki%' OR player LIKE '%Embiid%'",
        ),
    ),
    (
        "Meilleur contreur des Spurs ?",
        SQLGeneration(
            answerable=True,
            explanation="Filtre sur l'équipe SAS, tri par contres.",
            sql="SELECT player, team_code, blk, gp FROM player_season_stats WHERE team_code = 'SAS' ORDER BY blk DESC LIMIT 1",
        ),
    ),
    (
        "Joueurs de 30 ans ou plus avec un TS% supérieur à 60 sur au moins 50 matchs ?",
        SQLGeneration(
            answerable=True,
            explanation="Filtres multicritères âge / efficacité / volume.",
            sql="SELECT player, team_code, age, gp, ts_pct FROM player_season_stats WHERE age >= 30 AND ts_pct > 60 AND gp >= 50 ORDER BY ts_pct DESC LIMIT 20",
        ),
    ),
    (
        "Quelle équipe a le meilleur net rating moyen pondéré par les minutes ?",
        SQLGeneration(
            answerable=True,
            explanation="Moyenne du net rating pondérée par le temps de jeu total.",
            sql="SELECT team_code, ROUND(SUM(net_rtg * min * gp) / SUM(min * gp), 1) AS net_rtg_pondere FROM player_season_stats GROUP BY team_code ORDER BY net_rtg_pondere DESC LIMIT 5",
        ),
    ),
    (
        "Compare les rebonds de l'équipe à domicile et à l'extérieur.",
        SQLGeneration(answerable=False, explanation="Les données sont des totaux de saison sans distinction domicile/extérieur (la table matches est vide)."),
    ),
    (
        "Quel joueur a le meilleur % à 3 points sur les 5 derniers matchs ?",
        SQLGeneration(answerable=False, explanation="Aucune donnée match par match : seuls les totaux de la saison sont disponibles."),
    ),
]
FEW_SHOT_EXAMPLES = [{"question": q, "output": g.model_dump_json()} for q, g in _EXAMPLES]


_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex|truncate|grant)\b",
    re.I,
)


class UnsafeSQLError(ValueError):
    pass


def validate_sql(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Garde-fou : une seule requête de lecture, LIMIT imposé. Lève UnsafeSQLError sinon."""
    cleaned = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S).strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("Requête vide")
    if ";" in cleaned:
        raise UnsafeSQLError("Plusieurs instructions détectées")
    if not re.match(r"^(select|with)\b", cleaned, re.I):
        raise UnsafeSQLError("Seules les requêtes SELECT/WITH sont autorisées")
    if _FORBIDDEN.search(cleaned):
        raise UnsafeSQLError("Mot-clé de modification interdit")
    if not re.search(r"\blimit\s+\d+\s*$", cleaned, re.I):
        cleaned = f"SELECT * FROM ({cleaned}) LIMIT {max_rows}"
    return cleaned


def _build_prompt() -> ChatPromptTemplate:
    example_prompt = ChatPromptTemplate.from_messages([("human", "{question}"), ("ai", "{output}")])
    few_shot = FewShotChatMessagePromptTemplate(examples=FEW_SHOT_EXAMPLES, example_prompt=example_prompt)
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Tu es un expert SQL (dialecte {dialect}) pour une base de statistiques NBA. "
                "Traduis la question en UNE requête SQL, ou indique qu'elle est sans réponse possible.\n\n"
                "{schema}\n\nExemples :",
            ),
            few_shot,
            ("human", "{question}{error_feedback}"),
        ]
    )


class SQLToolInput(BaseModel):
    question: str = Field(description="Question chiffrée sur les statistiques NBA, en langage naturel")


class NBASQLTool:
    def __init__(self, db_uri: str | None = None, llm=None):
        settings = get_settings()
        if db_uri is None and not settings.database_path.exists():
            raise FileNotFoundError(
                f"Base {settings.database_path} absente : lancez `python scripts/load_excel_to_db.py`."
            )
        # view_support=False : SQLAlchemy ne sait pas lister les vues matérialisées SQLite. La vue
        # player_season_stats reste interrogeable ; elle est décrite au LLM via SCHEMA_DOC.
        self.db = SQLDatabase.from_uri(db_uri or settings.database_url_readonly, sample_rows_in_table_info=2)
        self._llm = llm
        self._chain = None

    @property
    def chain(self):
        # Construction paresseuse : permet d'utiliser execute()/validate_sql sans clé API.
        if self._chain is None:
            llm = self._llm or langchain_chat()
            self._chain = _build_prompt().partial(
                dialect=self.db.dialect, schema=SCHEMA_DOC
            ) | llm.with_structured_output(SQLGeneration)
        return self._chain

    def generate(self, question: str, error_feedback: str = "") -> SQLGeneration:
        return self.chain.invoke({"question": question, "error_feedback": error_feedback})

    def execute(self, sql: str) -> tuple[list[str], list[list], bool]:
        safe_sql = validate_sql(sql)
        with self.db._engine.connect() as conn:
            cursor = conn.execute(text(safe_sql))
            columns = list(cursor.keys())
            rows = [list(r) for r in cursor.fetchmany(MAX_ROWS + 1)]
        truncated = len(rows) > MAX_ROWS
        return columns, rows[:MAX_ROWS], truncated

    def run(self, question: str) -> SQLResult:
        with logfire.span("tool sql", question=question) as span:
            feedback = ""
            generation: SQLGeneration | None = None
            for attempt in (1, 2):
                generation = self.generate(question, feedback)
                span.set_attribute(f"sql_attempt_{attempt}", generation.sql or "")
                if not generation.answerable:
                    logger.info("SQL : question jugée sans réponse possible — %s", generation.explanation)
                    return SQLResult(question=question, sql=None, answerable=False,
                                     explanation=generation.explanation)
                try:
                    columns, rows, truncated = self.execute(generation.sql)
                except Exception as exc:
                    logger.warning("SQL tentative %d en erreur : %s", attempt, exc, extra={"sql": generation.sql})
                    feedback = (
                        f"\n\n(Ta requête précédente `{generation.sql}` a échoué avec l'erreur : {exc}. Corrige-la.)"
                    )
                    continue
                span.set_attribute("row_count", len(rows))
                logger.info("SQL OK (%d lignes) : %s", len(rows), generation.sql)
                return SQLResult(
                    question=question, sql=generation.sql, answerable=True, explanation=generation.explanation,
                    columns=columns, rows=rows, row_count=len(rows), truncated=truncated,
                )
            return SQLResult(
                question=question, sql=generation.sql if generation else None, answerable=True,
                explanation=generation.explanation if generation else "", error=feedback.strip(),
            )

    def as_langchain_tool(self) -> StructuredTool:
        return StructuredTool.from_function(
            func=lambda question: self.run(question).as_context(),
            name="nba_stats_sql",
            description=(
                "Interroge la base SQL des statistiques NBA 2024-25 (totaux par joueur, équipes). "
                "À utiliser pour toute question chiffrée : classements, moyennes, comparaisons, pourcentages."
            ),
            args_schema=SQLToolInput,
        )
