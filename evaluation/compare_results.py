"""Comparatif avant/après : tableaux Markdown + graphiques PNG, injectés dans docs/rapport.md.

Lit les derniers résultats de chaque système dans evaluation/results/ (ou ceux passés en argument),
produit :
  - docs/img/metrics_overall.png       : métriques globales baseline vs agent, avec cibles
  - docs/img/metrics_by_category.png   : factual_correctness et faithfulness par catégorie
  - docs/results_tables.md             : tableaux comparatifs
et remplace la section entre les marqueurs RESULTS de docs/rapport.md.

Usage :
    python evaluation/compare_results.py [--baseline <..._scores.csv>] [--agent <..._scores.csv>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_ragas import RAGAS_METRICS, RESULTS_DIR, TARGETS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "docs" / "img"
REPORT = ROOT / "docs" / "rapport.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

# Palette du thème « clean » (skill dataviz) : baseline en gris neutre, agent en bleu.
COLORS = {"baseline": "#A0A7B4", "agent": "#3B6FD8"}
TEXT, MUTED, GRID = "#2B2F36", "#6B7280", "#E8EBF0"
LABELS = {
    "faithfulness": "Faithfulness", "answer_relevancy": "Answer relevancy",
    "context_precision": "Context precision", "context_recall": "Context recall",
    "factual_correctness": "Factual correctness", "routing_ok": "Routage correct",
    "refusal_ok": "Refus correct (hors périmètre)",
}
CATEGORY_ORDER = ["simple", "complexe", "bruite", "textuel", "mixte", "hors_perimetre"]
COMPARED = RAGAS_METRICS + ["refusal_ok"]


def latest_scores(system: str) -> Path:
    files = sorted(RESULTS_DIR.glob(f"{system}_*_scores.csv"))
    if not files:
        raise SystemExit(f"Aucun résultat pour « {system} » : lancez evaluate_ragas.py --system {system}")
    return files[-1]


def load_scores(baseline: Path, agent: Path) -> pd.DataFrame:
    return pd.concat([pd.read_csv(baseline), pd.read_csv(agent)], ignore_index=True)


# --------------------------------------------------------------------------- tableaux
def overall_table(df: pd.DataFrame) -> pd.DataFrame:
    means = df.groupby("system")[COMPARED + ["latency_ms"]].mean(numeric_only=True).T
    table = pd.DataFrame({
        "Baseline": means.get("baseline"),
        "Agent": means.get("agent"),
    })
    table["Δ"] = table["Agent"] - table["Baseline"]
    table["Cible"] = [TARGETS.get(m) for m in table.index]
    table["Agent ≥ cible"] = [
        "—" if pd.isna(t) or pd.isna(a) else ("✅" if a >= t else "⚠️")
        for a, t in zip(table["Agent"], table["Cible"])
    ]
    table.index = [LABELS.get(m, "Latence moyenne (ms)") for m in table.index]
    return table


def category_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    pivot = df.pivot_table(index="category", columns="system", values=metric, aggfunc="mean")
    pivot = pivot.reindex([c for c in CATEGORY_ORDER if c in pivot.index])
    pivot["Δ"] = pivot.get("agent") - pivot.get("baseline")
    return pivot.rename(columns={"baseline": "Baseline", "agent": "Agent"})[["Baseline", "Agent", "Δ"]]


def _fmt(table: pd.DataFrame) -> str:
    # tabulate n'applique missingval qu'à None : les NaN sont convertis avant rendu.
    return table.astype(object).where(table.notna(), None).to_markdown(floatfmt=".2f", missingval="n/a")


def errors_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("system").agg(
        cas=("id", "count"),
        erreurs=("error", lambda s: int(s.notna().sum())),
        latence_p50_ms=("latency_ms", "median"),
        latence_p95_ms=("latency_ms", lambda s: s.quantile(0.95)),
    )


def worst_cases(df: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    agent = df[df["system"] == "agent"].copy()
    agent["score_moyen"] = agent[RAGAS_METRICS].mean(axis=1, numeric_only=True)
    cols = ["id", "category", "score_moyen", "factual_correctness", "faithfulness", "tools_used"]
    return agent.nsmallest(n, "score_moyen")[cols].set_index("id")


# --------------------------------------------------------------------------- graphiques
def _style(ax, title: str, subtitle: str) -> None:
    # Ordre vertical : titre, sous-titre, légende (posée par l'appelant juste au-dessus des axes).
    ax.set_title(title, loc="left", fontsize=14, color=TEXT, fontweight="bold", pad=46)
    ax.text(0, 1.10, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)


def plot_overall(df: pd.DataFrame) -> plt.Figure:
    means = df.groupby("system")[COMPARED].mean(numeric_only=True)
    metrics = [m for m in COMPARED if m in means.columns]
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.38
    for offset, system in ((-width / 2, "baseline"), (width / 2, "agent")):
        if system not in means.index:
            continue
        values = means.loc[system, metrics]
        bars = ax.bar([i + offset for i in range(len(metrics))], values.fillna(0), width,
                      color=COLORS[system], label="Baseline (prototype)" if system == "baseline" else "Agent (RAG + SQL)")
        ax.bar_label(bars, labels=["n/a" if pd.isna(v) else f"{v:.2f}" for v in values],
                     fontsize=9, color=TEXT, padding=2)
    for i, metric in enumerate(metrics):
        if metric in TARGETS:
            ax.hlines(TARGETS[metric], i - 0.45, i + 0.45, colors=MUTED, linestyles="dashed", linewidth=1.2,
                      label="Cible" if i == 0 else None)
    ax.set_xticks(range(len(metrics)), [LABELS[m] for m in metrics], rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score moyen (0-1)", color=MUTED)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False)
    _style(ax, "Scores RAGAS : avant / après", "Moyenne sur l'ensemble des cas de test ; pointillés = cible")
    fig.tight_layout()
    return fig


def plot_by_category(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, metric in zip(axes, ["factual_correctness", "faithfulness"]):
        pivot = df.pivot_table(index="category", columns="system", values=metric, aggfunc="mean")
        pivot = pivot.reindex([c for c in CATEGORY_ORDER if c in pivot.index])
        width = 0.38
        for offset, system in ((-width / 2, "baseline"), (width / 2, "agent")):
            if system in pivot.columns:
                bars = ax.bar([i + offset for i in range(len(pivot))], pivot[system].fillna(0), width,
                              color=COLORS[system],
                              label="Baseline (prototype)" if system == "baseline" else "Agent (RAG + SQL)")
                ax.bar_label(bars, labels=["" if pd.isna(v) else f"{v:.2f}" for v in pivot[system]],
                             fontsize=8, color=TEXT, padding=2)
        ax.axhline(TARGETS[metric], color=MUTED, linestyle="dashed", linewidth=1.2, label="Cible")
        ax.set_xticks(range(len(pivot)), pivot.index, rotation=20, ha="right")
        ax.set_ylim(0, 1.1)
        _style(ax, LABELS[metric], "Score moyen par catégorie de question")
    axes[0].set_ylabel("Score moyen (0-1)", color=MUTED)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- rapport
def build_markdown(df: pd.DataFrame, baseline: Path, agent: Path) -> str:
    return "\n\n".join([
        f"_Généré par `evaluation/compare_results.py` à partir de `{baseline.name}` et `{agent.name}`._",
        "### Synthèse globale", _fmt(overall_table(df)),
        "![Scores globaux](img/metrics_overall.png)",
        "### Factual correctness par catégorie", _fmt(category_table(df, "factual_correctness")),
        "### Faithfulness par catégorie", _fmt(category_table(df, "faithfulness")),
        "### Context recall par catégorie", _fmt(category_table(df, "context_recall")),
        "![Scores par catégorie](img/metrics_by_category.png)",
        "### Fiabilité et latence", _fmt(errors_table(df)),
        "### Cas les plus faibles de l'agent", _fmt(worst_cases(df)),
    ])


def inject(markdown: str, report: Path) -> None:
    content = report.read_text(encoding="utf-8")
    if START not in content or END not in content:
        raise SystemExit(f"Marqueurs {START} / {END} absents de {report}")
    head, rest = content.split(START, 1)
    _, tail = rest.split(END, 1)
    report.write_text(f"{head}{START}\n{markdown}\n{END}{tail}", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--agent", type=Path)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--img-dir", type=Path, default=IMG_DIR)
    args = parser.parse_args()

    baseline = args.baseline or latest_scores("baseline")
    agent = args.agent or latest_scores("agent")
    df = load_scores(baseline, agent)

    args.img_dir.mkdir(parents=True, exist_ok=True)
    plot_overall(df).savefig(args.img_dir / "metrics_overall.png", dpi=150, bbox_inches="tight")
    plot_by_category(df).savefig(args.img_dir / "metrics_by_category.png", dpi=150, bbox_inches="tight")

    markdown = build_markdown(df, baseline, agent)
    (args.report.parent / "results_tables.md").write_text(markdown + "\n", encoding="utf-8")
    inject(markdown, args.report)
    print(f"Rapport mis à jour : {args.report}\nGraphiques : {args.img_dir}")


if __name__ == "__main__":
    main()
