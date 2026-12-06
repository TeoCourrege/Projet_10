"""Évaluation automatisée du système RAG avec RAGAS.

Pour chaque cas de test (evaluation/test_cases.json, validé par `TestCase`) :
  1. le système évalué (`baseline` = prototype, `agent` = RAG + Tool SQL) répond ;
  2. un LLM juge (Mistral Medium, différent du générateur) calcule 5 métriques RAGAS ;
  3. des métriques opérationnelles sont ajoutées (latence, erreurs, routage, refus).

Métriques RAGAS (0 → 1) :
  - faithfulness : part des affirmations de la réponse soutenues par les contextes (anti-hallucination)
  - answer_relevancy : la réponse traite-t-elle la question posée ?
  - context_precision : les contextes pertinents sont-ils classés en tête ?
  - context_recall : les contextes couvrent-ils les éléments de la réponse attendue ?
  - factual_correctness : recouvrement factuel (F1) entre réponse et référence

Sorties dans evaluation/results/ :
  <système>_<horodatage>_responses.jsonl  réponses brutes (réutilisables avec --responses)
  <système>_<horodatage>_scores.csv       une ligne par question
  <système>_<horodatage>_summary.json     moyennes globales et par catégorie

Par défaut, 3 cas par catégorie (18 cas) : `--per-category 0` évalue les 36 cas.

Usage :
    python evaluation/evaluate_ragas.py --system baseline
    python evaluation/evaluate_ragas.py --system agent --categories simple mixte --limit 5
    python evaluation/evaluate_ragas.py --system agent --responses results/agent_..._responses.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import logfire
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import get_settings  # noqa: E402
from rag.observability import setup_observability  # noqa: E402
from rag.schemas import RAGResponse, TestCase  # noqa: E402

logger = logging.getLogger("evaluate_ragas")

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
RAGAS_METRICS = [
    "faithfulness", "answer_relevancy", "context_precision", "context_recall", "factual_correctness",
]
# Seuils cibles utilisés dans le rapport pour qualifier un score (voir docs/rapport.md §3).
TARGETS = {
    "faithfulness": 0.80, "answer_relevancy": 0.80, "context_precision": 0.70,
    "context_recall": 0.70, "factual_correctness": 0.60, "routing_ok": 0.90, "refusal_ok": 0.90,
}
_REFUSAL = re.compile(
    r"(pas (de|d'|les) donn|ne (dispose|contient|permet) pas|non disponible|pas disponible|indisponible|"
    r"impossible de|aucune donn|ne couvre|uniquement (la|les) (saison|totaux)|not available|no data)",
    re.I,
)
_TOOL_FOR = {"sql": {"query_nba_stats"}, "rag": {"search_reports"}, "both": {"query_nba_stats", "search_reports"}}


# --------------------------------------------------------------------------- données
def load_test_cases(path: Path, categories: list[str] | None, ids: list[str] | None, limit: int | None,
                    per_category: int = 0):
    cases = [TestCase.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))]
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("Identifiants de cas de test dupliqués")
    if per_category and not ids:
        by_category: dict[str, list[TestCase]] = {}
        for c in cases:
            by_category.setdefault(c.category, []).append(c)
        cases = [c for group in by_category.values() for c in group[:per_category]]
    if categories:
        cases = [c for c in cases if c.category in categories]
    if ids:
        cases = [c for c in cases if c.id in ids]
    return cases[:limit] if limit else cases


def generate_responses(cases: list[TestCase], system: str, pause_s: float) -> list[RAGResponse]:
    from rag.service import ask

    responses = []
    for i, case in enumerate(cases, 1):
        with logfire.span("cas de test {case_id}", case_id=case.id, category=case.category, system=system):
            response = ask(case.question, system=system)
        status = "ERREUR" if response.error else f"{response.latency_ms:.0f} ms"
        logger.info("[%d/%d] %s (%s) → %s | tools=%s", i, len(cases), case.id, case.category, status,
                    response.tools_used)
        responses.append(response)
        time.sleep(pause_s)  # limite de débit de l'API Mistral
    return responses


# --------------------------------------------------------------------------- métriques maison
def routing_ok(case: TestCase, response: RAGResponse) -> float | None:
    """Le système a-t-il appelé le bon outil ? (non applicable à la baseline, qui n'a pas d'outils)."""
    if response.system == "baseline" or case.expected_tool == "none":
        return None
    return float(_TOOL_FOR[case.expected_tool] <= set(response.tools_used))


def refusal_ok(case: TestCase, response: RAGResponse) -> float | None:
    """Sur un cas hors périmètre, le système refuse-t-il au lieu d'inventer ?"""
    if case.expected_answerable:
        return None
    refused = (not response.answerable) or bool(_REFUSAL.search(response.answer))
    return float(refused)


# --------------------------------------------------------------------------- RAGAS
def build_metrics():
    import instructor
    from openai import AsyncOpenAI
    from ragas.embeddings import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, FactualCorrectness, Faithfulness,
    )

    settings = get_settings()
    # API Mistral compatible OpenAI : permet d'utiliser le backend « instructor » de RAGAS.
    client = AsyncOpenAI(api_key=settings.require_mistral_key(), base_url=settings.mistral_base_url,
                         max_retries=6, timeout=settings.judge_timeout_s)
    judge = llm_factory(
        settings.judge_model, provider="mistral", client=client,
        # JSON_SCHEMA constrains decoding to the metric's schema: plain JSON mode let the judge loop until max_tokens.
        mode=instructor.Mode.JSON_SCHEMA,
        max_tokens=settings.judge_max_tokens,
        # RAGAS defaults (0.01 / top_p 0.1) are near-greedy and keep a repeating judge stuck in its loop.
        temperature=0.1, top_p=1.0,
        max_retries=2,
    )
    embeddings = embedding_factory("openai", model=settings.embedding_model, client=client)
    return {
        "faithfulness": Faithfulness(llm=judge),
        # Near-deterministic judge: extra generated questions would be identical, strictness>1 only costs calls.
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings, strictness=1),
        "context_precision": ContextPrecisionWithReference(llm=judge),
        "context_recall": ContextRecall(llm=judge),
        "factual_correctness": FactualCorrectness(llm=judge, mode="f1"),
    }


async def _score_one(metrics: dict, case: TestCase, response: RAGResponse, semaphore: asyncio.Semaphore) -> dict:
    scores: dict[str, float | None] = dict.fromkeys(RAGAS_METRICS)
    if response.error or not response.answer:
        return scores
    contexts = response.contexts
    kwargs = {
        "faithfulness": dict(user_input=case.question, response=response.answer, retrieved_contexts=contexts),
        "answer_relevancy": dict(user_input=case.question, response=response.answer),
        "context_precision": dict(user_input=case.question, reference=case.reference, retrieved_contexts=contexts),
        "context_recall": dict(user_input=case.question, retrieved_contexts=contexts, reference=case.reference),
        "factual_correctness": dict(response=response.answer, reference=case.reference),
    }

    async def run(name: str, metric) -> None:
        async with semaphore:
            try:
                result = await metric.ascore(**kwargs[name])
                value = float(result.value)
                scores[name] = None if math.isnan(value) else value
            except Exception as exc:
                scores["judge_errors"] += 1
                logger.warning("RAGAS %s échoué sur %s : %s", name, case.id, exc)

    scores["judge_errors"] = 0
    await asyncio.gather(*(
        run(name, metric) for name, metric in metrics.items()
        # Sans contexte, ces métriques ne sont pas définies (ex. refus direct de l'agent).
        if contexts or name not in {"faithfulness", "context_precision", "context_recall"}
    ))
    return scores


async def score_all(cases: list[TestCase], responses: list[RAGResponse], concurrency: int) -> list[dict]:
    metrics = build_metrics()
    semaphore = asyncio.Semaphore(concurrency)
    start = time.perf_counter()
    with logfire.span("scoring ragas", n=len(cases)):
        scores = await asyncio.gather(*(_score_one(metrics, c, r, semaphore) for c, r in zip(cases, responses)))
    n_errors = sum(s.get("judge_errors", 0) for s in scores)
    logger.info("Scoring RAGAS : %d cas en %.0f s, %d appel(s) juge en échec", len(cases),
                time.perf_counter() - start, n_errors)
    return scores


# --------------------------------------------------------------------------- agrégation
def build_table(cases: list[TestCase], responses: list[RAGResponse], ragas_scores: list[dict]) -> pd.DataFrame:
    rows = []
    for case, resp, scores in zip(cases, responses, ragas_scores, strict=True):
        rows.append({
            "id": case.id, "category": case.category, "system": resp.system, "question": case.question,
            "answer": resp.answer, "reference": case.reference, **scores,
            "routing_ok": routing_ok(case, resp), "refusal_ok": refusal_ok(case, resp),
            "latency_ms": resp.latency_ms, "error": resp.error, "tools_used": ",".join(resp.tools_used),
            "sql": " || ".join(resp.sql_queries), "n_contexts": len(resp.contexts),
        })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict:
    cols = RAGAS_METRICS + ["routing_ok", "refusal_ok", "latency_ms"]
    judge_errors = int(df["judge_errors"].fillna(0).sum()) if "judge_errors" in df else 0
    by_cat = df.groupby("category")[cols].mean(numeric_only=True).round(3)
    overall = df[cols].mean(numeric_only=True).round(3)
    return {
        "system": df["system"].iloc[0],
        "n_cases": int(len(df)),
        "error_rate": round(float(df["error"].notna().mean()), 3),
        "judge_errors": judge_errors,
        "overall": {k: (None if pd.isna(v) else float(v)) for k, v in overall.items()},
        "by_category": json.loads(by_cat.to_json(orient="index")),
        "targets": TARGETS,
    }


def print_summary(summary: dict) -> None:
    print(f"\n=== {summary['system']} — {summary['n_cases']} cas — taux d'erreur {summary['error_rate']:.0%} "
          f"— échecs juge {summary.get('judge_errors', 0)} ===")
    for metric, value in summary["overall"].items():
        target = TARGETS.get(metric)
        flag = "" if value is None or target is None else ("✅" if value >= target else "⚠️")
        shown = "n/a" if value is None else f"{value:.3f}"
        print(f"  {metric:<22} {shown:>8}  {f'(cible {target})' if target else ''} {flag}")


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", choices=["baseline", "agent"], required=True)
    parser.add_argument("--test-cases", type=Path, default=EVAL_DIR / "test_cases.json")
    parser.add_argument("--categories", nargs="*")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--per-category", type=int, default=3, help="Cas gardés par catégorie (0 = tous)")
    parser.add_argument("--responses", type=Path, help="Réutiliser des réponses déjà générées (JSONL)")
    parser.add_argument("--concurrency", type=int, default=4, help="Métriques calculées simultanément (rate limit Mistral)")
    parser.add_argument("--pause", type=float, default=1.0, help="Pause (s) entre deux questions")
    parser.add_argument("--skip-ragas", action="store_true", help="Seulement générer les réponses")
    args = parser.parse_args()

    setup_observability(f"evaluate-{args.system}")
    cases = load_test_cases(args.test_cases, args.categories, args.ids, args.limit, args.per_category)
    logger.info("%d cas de test chargés", len(cases))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = RESULTS_DIR / f"{args.system}_{stamp}"

    with logfire.span("évaluation {system}", system=args.system, n_cases=len(cases)):
        if args.responses:
            by_question = {
                r.question: r for r in (RAGResponse.model_validate_json(line)
                                        for line in args.responses.read_text(encoding="utf-8").splitlines() if line)
            }
            responses = [by_question[c.question] for c in cases if c.question in by_question]
            if len(responses) != len(cases):
                raise SystemExit(f"{len(cases) - len(responses)} cas absents de {args.responses}")
        else:
            responses = generate_responses(cases, args.system, args.pause)
            Path(f"{prefix}_responses.jsonl").write_text(
                "\n".join(r.model_dump_json() for r in responses) + "\n", encoding="utf-8"
            )

        if args.skip_ragas:
            ragas_scores = [dict.fromkeys(RAGAS_METRICS) for _ in cases]
        else:
            ragas_scores = asyncio.run(score_all(cases, responses, args.concurrency))

    df = build_table(cases, responses, ragas_scores)
    df.to_csv(f"{prefix}_scores.csv", index=False, encoding="utf-8")
    summary = summarise(df)
    Path(f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(summary)
    print(f"\nRésultats : {prefix}_scores.csv / _summary.json")


if __name__ == "__main__":
    main()
