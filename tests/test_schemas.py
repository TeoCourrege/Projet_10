import json

import pytest
from pydantic import ValidationError

from rag.schemas import (
    AgentAnswer, PlayerStatsRow, PostMetadata, RAGRequest, SQLGeneration, SQLResult, TestCase,
)
from tests.conftest import ROOT


def _player(**overrides):
    base = dict(
        player="Test Player", team="BOS", age=25, gp=10, w=6, l=4, min=30.0, pts=200, fgm=80, fga=160,
        fg_pct=50.0, three_pm=20, three_pa=50, three_pct=40.0, ftm=20, fta=25, ft_pct=80.0, oreb=10,
        dreb=40, reb=50, ast=30, tov=10, stl=5, blk=3, pf=20, fp=400, dd2=1, td3=0, plus_minus=2.0,
        off_rtg=115, def_rtg=110, net_rtg=5, ast_pct=20, ast_to=3.0, ast_ratio=20, oreb_pct=3,
        dreb_pct=15, reb_pct=9, to_ratio=8, efg_pct=55, ts_pct=58, usg_pct=22, pace=100, pie=12, poss=700,
    )
    return {**base, **overrides}


def test_rag_request_normalises_and_rejects_noise():
    assert RAGRequest(question="  Qui   marque  le plus ?  ").question == "Qui marque le plus ?"
    with pytest.raises(ValidationError):
        RAGRequest(question="???")
    with pytest.raises(ValidationError):
        RAGRequest(question="x" * 1001)


def test_player_row_blocking_rules():
    assert PlayerStatsRow(**_player()).player == "Test Player"
    with pytest.raises(ValidationError, match="W\\+L"):
        PlayerStatsRow(**_player(w=7))
    with pytest.raises(ValidationError, match="réussis > tirs tentés"):
        PlayerStatsRow(**_player(fgm=200))
    with pytest.raises(ValidationError):
        PlayerStatsRow(**_player(team="XXX"))
    with pytest.raises(ValidationError):
        PlayerStatsRow(**_player(fg_pct=140))


def test_player_row_soft_rules_and_name_fix():
    row = PlayerStatsRow(**_player(player="Jaren Jackson Jr,", reb=51))
    assert row.player == "Jaren Jackson Jr."
    assert row.quality_warnings() == ["OREB+DREB=50 != REB=51"]


def test_post_metadata_filters_hallucinated_teams():
    meta = PostMetadata(title="Titre du post", topic="Sujet", teams_mentioned=["nyk", "IND", "PAR"])
    assert meta.teams_mentioned == ["IND", "NYK"]


def test_sql_generation_requires_query_when_answerable():
    with pytest.raises(ValidationError):
        SQLGeneration(answerable=True, explanation="x")
    assert SQLGeneration(answerable=False, explanation="pas de données").sql is None


def test_sql_result_context_rendering():
    ok = SQLResult(question="q", sql="SELECT 1", answerable=True, explanation="", columns=["a"], rows=[[1]], row_count=1)
    assert "SELECT 1" in ok.as_context() and "\n1" in ok.as_context()
    ko = SQLResult(question="q", sql=None, answerable=False, explanation="pas de split domicile")
    assert "non disponible" in ko.as_context()


def test_agent_answer_dedupes_sources():
    assert AgentAnswer(answer="a", answerable=True, sources=["x", " x", "y"]).sources == ["x", "y"]


def test_all_test_cases_are_valid_and_cover_every_category():
    cases = [TestCase.model_validate(c) for c in json.loads((ROOT / "evaluation/test_cases.json").read_text("utf-8"))]
    assert len({c.id for c in cases}) == len(cases)
    assert {c.category for c in cases} == {"simple", "complexe", "bruite", "textuel", "mixte", "hors_perimetre"}
    assert all(not c.expected_answerable for c in cases if c.category == "hors_perimetre")


def test_out_of_scope_case_must_be_unanswerable():
    with pytest.raises(ValidationError):
        TestCase(id="HP-99", category="hors_perimetre", question="Question ?", reference="Réf.", expected_tool="none")
