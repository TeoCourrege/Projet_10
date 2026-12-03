"""Contrats de données (Pydantic) de toute la chaîne.

Chaque frontière du système passe par un de ces modèles :
  extraction → RawDocument → CleanDocument → Chunk → (FAISS) → RetrievedChunk
  question   → RAGRequest  → (agent / SQL : SQLGeneration, SQLResult) → AgentAnswer → RAGResponse
  évaluation → TestCase
  ingestion Excel → TeamRow / PlayerStatsRow
Un enregistrement invalide est rejeté (et journalisé) au lieu de se propager silencieusement.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NBA_TEAM_CODES = frozenset(
    "ATL BKN BOS CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN "
    "NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS".split()
)


class _Strict(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


# ---------------------------------------------------------------------------
# Préparation des documents
# ---------------------------------------------------------------------------
class RawDocument(_Strict):
    doc_id: str
    source: str
    text: str
    extraction_method: Literal["ocr", "text_layer"]
    n_pages: int = Field(ge=1)


class PostMetadata(_Strict):
    """Métadonnées extraites d'un post Reddit par l'agent d'enrichissement (Pydantic AI)."""

    title: str = Field(min_length=3, max_length=300)
    posted_on: str | None = Field(None, description="Date de capture au format JJ/MM/AAAA si visible")
    teams_mentioned: list[str] = Field(default_factory=list, description="Codes NBA à 3 lettres")
    players_mentioned: list[str] = Field(default_factory=list)
    topic: str = Field(min_length=3, max_length=200, description="Sujet principal en une phrase")

    @field_validator("teams_mentioned")
    @classmethod
    def _known_teams(cls, v: list[str]) -> list[str]:
        # Le LLM peut halluciner des codes : on ne garde que les 30 franchises réelles.
        return sorted({code.upper() for code in v if code.upper() in NBA_TEAM_CODES})

    @field_validator("players_mentioned")
    @classmethod
    def _dedupe_players(cls, v: list[str]) -> list[str]:
        return sorted({p.strip() for p in v if p.strip()})


class CleanDocument(_Strict):
    doc_id: str
    source: str
    text: str = Field(min_length=200)
    removed_lines: int = Field(ge=0)
    metadata: PostMetadata | None = None


class Chunk(_Strict):
    chunk_id: str
    doc_id: str
    source: str
    text: str = Field(min_length=50)
    position: int = Field(ge=0)
    start_index: int = Field(ge=0)
    title: str | None = None
    teams: list[str] = Field(default_factory=list)
    players: list[str] = Field(default_factory=list)

    def text_for_embedding(self) -> str:
        """Le titre du post est préfixé au chunk : un commentaire isolé garde son contexte."""
        return f"[{self.title}]\n{self.text}" if self.title else self.text


class RetrievedChunk(_Strict):
    text: str
    source: str
    score: float = Field(ge=-1.0001, le=1.0001, description="Similarité cosinus")
    title: str | None = None


# ---------------------------------------------------------------------------
# Requêtes / réponses
# ---------------------------------------------------------------------------
class RAGRequest(_Strict):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _not_only_symbols(cls, v: str) -> str:
        if not re.search(r"[A-Za-zÀ-ÿ0-9]", v):
            raise ValueError("La question ne contient aucun caractère alphanumérique")
        return re.sub(r"\s+", " ", v)


class SQLGeneration(BaseModel):
    """Sortie structurée du LLM générateur de SQL."""

    answerable: bool = Field(description="False si les tables ne contiennent pas l'information demandée")
    sql: str | None = Field(None, description="Une seule requête SELECT SQLite, sans point-virgule final")
    explanation: str = Field(description="Une phrase : logique de la requête, ou raison de l'impossibilité")

    @model_validator(mode="after")
    def _sql_when_answerable(self) -> "SQLGeneration":
        if self.answerable and not self.sql:
            raise ValueError("answerable=True exige une requête SQL")
        return self


class SQLResult(_Strict):
    question: str
    sql: str | None
    answerable: bool
    explanation: str
    columns: list[str] = Field(default_factory=list)
    rows: list[list] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    error: str | None = None

    def as_context(self) -> str:
        """Représentation texte injectée dans le prompt et dans `retrieved_contexts` (RAGAS)."""
        if self.error:
            return f"[SQL] Erreur : {self.error}"
        if not self.answerable:
            return f"[SQL] Donnée non disponible dans la base : {self.explanation}"
        header = " | ".join(self.columns)
        lines = [" | ".join(str(c) for c in row) for row in self.rows]
        suffix = "\n(résultats tronqués)" if self.truncated else ""
        return f"[SQL] {self.sql}\n{header}\n" + "\n".join(lines) + suffix


class AgentAnswer(BaseModel):
    """Sortie structurée finale de l'agent."""

    answer: str = Field(min_length=1, description="Réponse en français, factuelle, chiffres sourcés")
    answerable: bool = Field(description="False si les données disponibles ne permettent pas de répondre")
    sources: list[str] = Field(default_factory=list, description="Fichiers ou tables utilisés")

    @field_validator("sources")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(s.strip() for s in v if s.strip()))


class RAGResponse(_Strict):
    system: Literal["baseline", "agent"]
    question: str
    answer: str
    answerable: bool = True
    contexts: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    sql_queries: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0)
    error: str | None = None


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
TestCategory = Literal["simple", "complexe", "bruite", "textuel", "mixte", "hors_perimetre"]


class TestCase(_Strict):
    __test__ = False  # nom commençant par « Test » : empêche pytest de le collecter

    id: str = Field(pattern=r"^[A-Z]{2,4}-\d{2}$")
    category: TestCategory
    question: str = Field(min_length=5)
    reference: str = Field(min_length=5, description="Réponse attendue (vérité terrain)")
    expected_tool: Literal["sql", "rag", "both", "none"]
    expected_answerable: bool = True
    notes: str | None = None

    @model_validator(mode="after")
    def _coherence(self) -> "TestCase":
        if self.category == "hors_perimetre" and self.expected_answerable:
            raise ValueError(f"{self.id}: un cas hors périmètre doit avoir expected_answerable=False")
        return self


# ---------------------------------------------------------------------------
# Ingestion Excel
# ---------------------------------------------------------------------------
class TeamRow(_Strict):
    code: str = Field(pattern=r"^[A-Z]{3}$")
    name: str = Field(min_length=3)

    @field_validator("code")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in NBA_TEAM_CODES:
            raise ValueError(f"Code équipe inconnu : {v}")
        return v


Pct = Field(ge=0, le=100)


class PlayerStatsRow(BaseModel):
    """Une ligne de la feuille « Données NBA » (totaux saison régulière)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    player: str = Field(min_length=2)
    team: str = Field(pattern=r"^[A-Z]{3}$")
    age: int = Field(ge=17, le=50)
    gp: int = Field(ge=0, le=82)
    w: int = Field(ge=0)
    l: int = Field(ge=0)
    min: float = Field(ge=0, le=48, description="Minutes moyennes par match")
    pts: int = Field(ge=0)
    fgm: int = Field(ge=0)
    fga: int = Field(ge=0)
    fg_pct: float = Pct
    three_pm: int = Field(ge=0)
    three_pa: int = Field(ge=0)
    three_pct: float = Pct
    ftm: int = Field(ge=0)
    fta: int = Field(ge=0)
    ft_pct: float = Pct
    oreb: int = Field(ge=0)
    dreb: int = Field(ge=0)
    reb: int = Field(ge=0)
    ast: int = Field(ge=0)
    tov: int = Field(ge=0)
    stl: int = Field(ge=0)
    blk: int = Field(ge=0)
    pf: int = Field(ge=0)
    fp: float
    dd2: int = Field(ge=0)
    td3: int = Field(ge=0)
    plus_minus: float
    off_rtg: float
    def_rtg: float
    net_rtg: float
    ast_pct: float = Pct
    ast_to: float = Field(ge=0)
    ast_ratio: float = Field(ge=0)
    oreb_pct: float = Pct
    dreb_pct: float = Pct
    reb_pct: float = Pct
    to_ratio: float = Field(ge=0)
    efg_pct: float = Field(ge=0, le=150)
    ts_pct: float = Field(ge=0, le=150)
    usg_pct: float = Pct
    pace: float = Field(ge=0)
    pie: float
    poss: int = Field(ge=0)

    @field_validator("player")
    @classmethod
    def _fix_suffix(cls, v: str) -> str:
        # La source écrit « Jaren Jackson Jr, » : on normalise en « Jr. ».
        return re.sub(r"\b(Jr|Sr),$", r"\1.", v)

    @field_validator("team")
    @classmethod
    def _known_team(cls, v: str) -> str:
        if v not in NBA_TEAM_CODES:
            raise ValueError(f"Code équipe inconnu : {v}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> "PlayerStatsRow":
        """Règles bloquantes : une violation signifie une ligne corrompue."""
        errors = []
        if self.w + self.l != self.gp:
            errors.append(f"W+L ({self.w}+{self.l}) != GP ({self.gp})")
        if self.fgm > self.fga or self.three_pm > self.three_pa or self.ftm > self.fta:
            errors.append("tirs réussis > tirs tentés")
        if self.three_pm > self.fgm:
            errors.append("3PM > FGM")
        if errors:
            raise ValueError(f"{self.player}: " + "; ".join(errors))
        return self

    def quality_warnings(self) -> list[str]:
        """Règles non bloquantes : incohérences mineures connues de la source, signalées."""
        warnings = []
        if self.oreb + self.dreb != self.reb:
            warnings.append(f"OREB+DREB={self.oreb + self.dreb} != REB={self.reb}")
        return warnings
