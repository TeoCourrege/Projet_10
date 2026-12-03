import sys

from rag.schemas import RAGResponse, TestCase
from tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "evaluation"))
from evaluate_ragas import RAGAS_METRICS, build_table, refusal_ok, routing_ok, summarise  # noqa: E402

CASE_SQL = TestCase(id="SIM-01", category="simple", question="Points de SGA ?", reference="2485 points", expected_tool="sql")
CASE_MIX = TestCase(id="MIX-01", category="mixte", question="Randle ?", reference="18,7 points", expected_tool="both")
CASE_HP = TestCase(id="HP-01", category="hors_perimetre", question="5 derniers matchs ?", reference="Impossible",
                   expected_tool="none", expected_answerable=False)


def _resp(system="agent", tools=(), answer="ok", answerable=True):
    return RAGResponse(system=system, question="q", answer=answer, answerable=answerable,
                       tools_used=list(tools), latency_ms=100)


def test_routing_ok():
    assert routing_ok(CASE_SQL, _resp(tools=["query_nba_stats"])) == 1.0
    assert routing_ok(CASE_SQL, _resp(tools=["search_reports"])) == 0.0
    assert routing_ok(CASE_MIX, _resp(tools=["query_nba_stats"])) == 0.0
    assert routing_ok(CASE_MIX, _resp(tools=["search_reports", "query_nba_stats"])) == 1.0
    assert routing_ok(CASE_SQL, _resp(system="baseline")) is None


def test_refusal_ok():
    assert refusal_ok(CASE_HP, _resp(answerable=False)) == 1.0
    assert refusal_ok(CASE_HP, _resp(system="baseline", answer="Je ne dispose pas des données par match.")) == 1.0
    assert refusal_ok(CASE_HP, _resp(system="baseline", answer="Stephen Curry avec 52 %.")) == 0.0
    assert refusal_ok(CASE_SQL, _resp()) is None


def test_build_table_and_summary():
    cases = [CASE_SQL, CASE_HP]
    responses = [_resp(tools=["query_nba_stats"]), _resp(answerable=False)]
    scores = [dict.fromkeys(RAGAS_METRICS, 0.8), dict.fromkeys(RAGAS_METRICS)]
    summary = summarise(build_table(cases, responses, scores))
    assert summary["n_cases"] == 2 and summary["error_rate"] == 0
    assert summary["overall"]["faithfulness"] == 0.8
    assert summary["overall"]["refusal_ok"] == 1.0
    assert set(summary["by_category"]) == {"simple", "hors_perimetre"}
