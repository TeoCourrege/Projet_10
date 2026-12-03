"""Tests de l'agent sans appel API : le LLM est remplacé par un FunctionModel scripté."""
import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from rag.agent import AgentDeps, _significant_numbers, build_agent
from rag.schemas import SQLGeneration
from rag.sql_tool import NBASQLTool

TOP_SCORER_SQL = "SELECT player, team_code, pts FROM player_season_stats ORDER BY pts DESC LIMIT 1"


@pytest.fixture
def fake_sql(nba_db):
    class FakeSQL(NBASQLTool):
        def generate(self, question, error_feedback=""):
            return SQLGeneration(answerable=True, explanation="top scoreur", sql=TOP_SCORER_SQL)

    return FakeSQL(db_uri=f"sqlite:///file:{nba_db.as_posix()}?mode=ro&uri=true")


def scripted_model(tool: str | None, answers: list[str]) -> tuple[FunctionModel, list[int]]:
    """Appelle `tool` une fois, puis renvoie successivement les réponses de `answers`."""
    final_calls = []

    def fn(messages, info: AgentInfo):
        returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        if tool and not any(r.tool_name == tool for r in returns):
            return ModelResponse(parts=[ToolCallPart(tool, {"question": "meilleur marqueur"})])
        answer = answers[min(len(final_calls), len(answers) - 1)]
        final_calls.append(1)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name,
                                                 {"answer": answer, "answerable": True, "sources": ["base SQL"]})])

    return FunctionModel(fn), final_calls


def test_significant_numbers_ignores_small_ints_and_season():
    assert _significant_numbers("Top 5 en 2024-25 : 2485 points, 44,6 % à 3 pts") == {"2485", "44.6"}


def test_agent_routes_numeric_question_to_sql(fake_sql):
    model, _ = scripted_model("query_nba_stats", ["Shai Gilgeous-Alexander (OKC) : 2485 points."])
    deps = AgentDeps(store=None, sql=fake_sql)
    result = build_agent(model).run_sync("Qui a marqué le plus de points ?", deps=deps)
    assert result.output.answerable
    assert deps.tools_used == ["query_nba_stats"]
    assert deps.sql_queries == [TOP_SCORER_SQL]
    assert "2485" in deps.contexts[0]


def test_hallucinated_number_triggers_a_retry(fake_sql):
    model, final_calls = scripted_model("query_nba_stats", ["SGA : 2600 points.", "SGA : 2485 points."])
    deps = AgentDeps(store=None, sql=fake_sql)
    result = build_agent(model).run_sync("Qui a marqué le plus de points ?", deps=deps)
    assert result.output.answer == "SGA : 2485 points."
    assert len(final_calls) == 2


def test_numbers_without_any_tool_call_are_rejected(fake_sql):
    model, _ = scripted_model(None, ["SGA : 2485 points."])
    with pytest.raises(UnexpectedModelBehavior):
        build_agent(model).run_sync("Qui a marqué le plus ?", deps=AgentDeps(store=None, sql=fake_sql))
