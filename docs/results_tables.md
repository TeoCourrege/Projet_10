_Généré par `evaluation/compare_results.py` à partir de `baseline_20261203_200418_scores.csv` et `agent_20261203_201039_scores.csv`._

### Synthèse globale

|                                |   Baseline |   Agent |        Δ |   Cible | Agent ≥ cible   |
|:-------------------------------|-----------:|--------:|---------:|--------:|:----------------|
| Faithfulness                   |       0.28 |    0.67 |     0.39 |    0.80 | ⚠️              |
| Answer relevancy               |       0.82 |    0.70 |    -0.13 |    0.80 | ⚠️              |
| Context precision              |       0.34 |    0.71 |     0.37 |    0.70 | ✅               |
| Context recall                 |       0.33 |    0.62 |     0.29 |    0.70 | ⚠️              |
| Factual correctness            |       0.08 |    0.31 |     0.23 |    0.60 | ⚠️              |
| Refus correct (hors périmètre) |       0.33 |    1.00 |     0.67 |    0.90 | ✅               |
| Latence moyenne (ms)           |    5702.67 | 3134.11 | -2568.56 |  n/a    | —               |

![Scores globaux](img/metrics_overall.png)

### Factual correctness par catégorie

| category       |   Baseline |   Agent |     Δ |
|:---------------|-----------:|--------:|------:|
| simple         |       0.05 |    0.17 |  0.12 |
| complexe       |       0.00 |    0.24 |  0.24 |
| bruite         |       0.05 |    0.22 |  0.16 |
| textuel        |       0.26 |    0.13 | -0.13 |
| mixte          |       0.00 |    0.30 |  0.30 |
| hors_perimetre |       0.10 |    0.80 |  0.71 |

### Faithfulness par catégorie

| category       |   Baseline |   Agent |     Δ |
|:---------------|-----------:|--------:|------:|
| simple         |       0.39 |    0.22 | -0.17 |
| complexe       |       0.42 |    0.63 |  0.21 |
| bruite         |       0.25 |    0.92 |  0.67 |
| textuel        |       0.48 |    0.61 |  0.13 |
| mixte          |       0.08 |    0.95 |  0.87 |
| hors_perimetre |       0.00 |    0.69 |  0.69 |

### Context recall par catégorie

| category       |   Baseline |   Agent |     Δ |
|:---------------|-----------:|--------:|------:|
| simple         |       0.17 |    0.56 |  0.39 |
| complexe       |       0.00 |    0.83 |  0.83 |
| bruite         |       0.22 |    0.67 |  0.44 |
| textuel        |       0.92 |    0.42 | -0.50 |
| mixte          |       0.33 |    0.56 |  0.22 |
| hors_perimetre |       0.33 |    0.67 |  0.33 |

![Scores par catégorie](img/metrics_by_category.png)

### Fiabilité et latence

| system   |   cas |   erreurs |   latence_p50_ms |   latence_p95_ms |
|:---------|------:|----------:|-----------------:|-----------------:|
| agent    |    18 |         0 |          2724.40 |          4528.22 |
| baseline |    18 |         0 |          5215.00 |         10664.53 |

### Cas les plus faibles de l'agent

| id     | category   |   score_moyen |   factual_correctness |   faithfulness | tools_used                     |
|:-------|:-----------|--------------:|----------------------:|---------------:|:-------------------------------|
| TXT-01 | textuel    |          0.31 |                  0.00 |           0.83 | search_reports                 |
| TXT-03 | textuel    |          0.40 |                  0.29 |           0.60 | search_reports                 |
| SIM-01 | simple     |          0.44 |                  0.00 |           0.00 | query_nba_stats                |
| MIX-03 | mixte      |          0.52 |                  0.57 |           1.00 | query_nba_stats,search_reports |
| TXT-02 | textuel    |          0.54 |                  0.09 |           0.41 | search_reports                 |
| SIM-02 | simple     |          0.56 |                  0.00 |           0.00 | query_nba_stats                |
| MIX-01 | mixte      |          0.57 |                  0.33 |           0.86 | query_nba_stats,search_reports |
| CPX-02 | complexe   |          0.58 |                  0.00 |           0.00 | query_nba_stats                |
