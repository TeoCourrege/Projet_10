# SportSee — Assistant IA d'analyse de performance NBA

Assistant qui répond aux questions des entraîneurs et analystes en combinant deux sources :

- **des statistiques chiffrées** (saison régulière NBA 2024-25, 569 joueurs) stockées dans une base SQL ;
- **des discussions textuelles** (fils Reddit r/nba des playoffs 2025) consultées par recherche sémantique (RAG).

Le projet comprend l'audit du prototype d'origine, sa fiabilisation (validation Pydantic, traçage Logfire),
l'ajout d'un Tool SQL, et une **évaluation RAGAS avant/après**. Le compte rendu complet est dans
[`docs/rapport.md`](docs/rapport.md).

> **En une phrase** : quand on pose une question, un agent décide s'il faut interroger la base de
> statistiques (questions chiffrées), les discussions (questions d'opinion) ou les deux, puis rédige une
> réponse dont chaque chiffre est vérifié.

---

## Sommaire
1. [Architecture](#1-architecture)
2. [Installation](#2-installation)
3. [Mise en route pas à pas](#3-mise-en-route-pas-à-pas)
4. [API REST](#4-api-rest)
5. [Évaluation](#5-évaluation)
6. [Suivi avec Pydantic Logfire](#6-suivi-avec-pydantic-logfire)
7. [Structure du dépôt](#7-structure-du-dépôt)
8. [Méthodologie RAG](#8-méthodologie-rag)
9. [Tests](#9-tests)
10. [Dépannage](#10-dépannage)
11. [Glossaire](#11-glossaire)

---

## 1. Architecture

### Architecture cible

```mermaid
flowchart LR
    subgraph Préparation["Préparation des données (hors ligne)"]
        PDF["PDF Reddit<br/>(captures d'écran)"] --> OCR["OCR EasyOCR"]
        OCR --> CLEAN["Nettoyage<br/>(menus, pubs, compteurs)"]
        CLEAN --> ENR["Enrichissement<br/>agent Pydantic AI"]
        ENR --> CHUNK["Chunking<br/>+ validation Pydantic"]
        CHUNK --> EMB["Embeddings<br/>mistral-embed"]
        EMB --> FAISS[("Index FAISS<br/>vector_db_v2/")]
        XLS["Excel NBA"] --> VAL["Validation Pydantic<br/>(PlayerStatsRow)"]
        VAL --> DB[("SQLite<br/>database/nba.db")]
        ENR -. "table reports" .-> DB
    end

    subgraph Service["Service (en ligne)"]
        U["Coach / analyste"] --> API["API FastAPI<br/>ou UI Streamlit"]
        API --> AG{"Agent Pydantic AI<br/>(mistral-small)"}
        AG -- "question d'opinion" --> T1["search_reports"]
        AG -- "question chiffrée" --> T2["query_nba_stats<br/>(Tool LangChain SQL)"]
        T1 --> FAISS
        T2 -- "SQL lecture seule" --> DB
        AG --> CHK["Contrôle : chaque chiffre<br/>vient d'un tool"]
        CHK --> R["AgentAnswer validé"]
    end

    subgraph Qualité["Qualité & observabilité"]
        EVAL["evaluate_ragas.py<br/>36 cas de test"] --> API
        LF["Pydantic Logfire<br/>(traces)"]
    end
    AG -. spans .-> LF
    T2 -. requêtes SQL .-> LF
```

### Avant / après

| | Prototype (baseline) | Version actuelle (agent) |
|---|---|---|
| Données chiffrées | Excel aplati en texte et découpé en chunks | Base SQL interrogée par un Tool NL→SQL |
| Texte Reddit | OCR brut (menus, pubs, compteurs inclus) | OCR nettoyé, un commentaire par paragraphe, titre préfixé |
| Orchestration | Recherche systématique → génération | Agent qui choisit ses outils (SQL, RAG, les deux) |
| Validation | Aucune | Pydantic à chaque frontière + contrôle des chiffres |
| Hors périmètre | Répond quand même (risque d'invention) | `answerable=false` + explication |
| Observabilité | `print` / logs texte | Logs JSON + traces Logfire |
| Évaluation | Aucune | RAGAS + métriques opérationnelles, 36 cas |

---

## 2. Installation

**Prérequis** : Python **3.12**, une clé API Mistral ([console.mistral.ai](https://console.mistral.ai/)) et,
en option, un compte [Logfire](https://logfire.pydantic.dev) (gratuit).

### Windows (PowerShell)

```powershell
cd P10_DSML
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt          # ou requirements-dev.txt pour lancer les tests
copy env.example .env                    # puis éditer .env : MISTRAL_API_KEY=...
```

> Si PowerShell refuse l'activation : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### macOS / Linux

```bash
cd P10_DSML
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp env.example .env                      # puis renseigner MISTRAL_API_KEY
```

`requirements.txt` ne contient que les paquets importés par le code, avec des versions figées.
EasyOCR installe PyTorch (environ 1 Go).

---

## 3. Mise en route pas à pas

Toutes les commandes se lancent depuis la racine du projet, environnement activé.

| # | Commande | Durée | Appels API | Résultat |
|---|---|---|---|---|
| 1 | `python scripts/build_index.py` | 5-15 min (OCR CPU) | ~5 (embeddings + enrichissement) | `vector_db_v2/`, `data/processed/documents.jsonl` |
| 2 | `python scripts/load_excel_to_db.py` | < 5 s | aucun | `database/nba.db` (569 joueurs, 30 équipes, 4 rapports) |
| 3 | `streamlit run app/MistralChat.py` | — | par question | interface de chat sur http://localhost:8501 |
| 4 | `uvicorn api.main:app` | — | par question | API sur http://localhost:8000 (doc : `/docs`) |

**Ordre recommandé : 1 puis 2.** L'étape 2 charge dans la table `reports` les documents produits par l'étape 1.
Si l'étape 2 tourne en premier, elle fonctionne quand même, sans les rapports : il suffit de la relancer ensuite.

Options utiles de `build_index.py` :
- `--reuse-legacy-ocr` : réutilise le texte OCR contenu dans l'index du prototype (`vector_db/`), sans EasyOCR. C'est l'option la plus rapide.
- `--no-enrich` : pas d'appel LLM pour les métadonnées (titre déduit du texte).
- `--dry-run` : s'arrête avant les embeddings (aucun appel API), pour vérifier extraction, nettoyage et chunking.

---

## 4. API REST

Lancement : `uvicorn api.main:app --reload`. La documentation interactive (Swagger) est sur
http://localhost:8000/docs.

| Méthode | Endpoint | Rôle |
|---|---|---|
| `GET` | `/health` | État des dépendances (clé API, index, base) |
| `POST` | `/ask` | Pose une question à l'agent (ou au prototype) |
| `POST` | `/search` | Recherche sémantique brute dans les rapports Reddit |

### `GET /health`

```bash
curl http://localhost:8000/health
```
```json
{"status": "ok", "mistral_key": true, "vector_index": true, "database": true}
```
`status` vaut `"degraded"` si un élément manque.

### `POST /ask`

| Champ | Type | Défaut | Description |
|---|---|---|---|
| `question` | string (3-1000 car.) | — | Question en langage naturel |
| `system` | `"agent"` \| `"baseline"` | `"agent"` | `baseline` = prototype d'origine, pour comparer |
| `k` | int (1-20) | 5 | Nombre de passages récupérés |

```bash
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Qui a le meilleur pourcentage à 3 points avec au moins 300 tentatives ?"}'
```

Sous Windows PowerShell, utiliser `curl.exe` et échapper les guillemets, ou plus simplement :
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType "application/json" `
  -Body '{"question": "Compare Jokic et Giannis en points, rebonds et passes par match"}'
```

Réponse (`RAGResponse`) :
```json
{
  "system": "agent",
  "question": "Qui a le meilleur pourcentage à 3 points avec au moins 300 tentatives ?",
  "answer": "Zach LaVine (SAC) affiche le meilleur pourcentage à 3 points : 44,6 % (237/533)…",
  "answerable": true,
  "contexts": ["[SQL] SELECT player, team_code, three_pct, … LIMIT 5\nplayer | team_code | three_pct …"],
  "sources": ["base SQL : player_season_stats"],
  "tools_used": ["query_nba_stats"],
  "sql_queries": ["SELECT player, team_code, three_pct, three_pm, three_pa FROM player_season_stats WHERE three_pa >= 300 ORDER BY three_pct DESC LIMIT 5"],
  "latency_ms": 3120.4,
  "error": null
}
```

Codes d'erreur : `422` (question invalide, par exemple vide ou trop longue), `502` (erreur côté LLM ou
système, détail dans `detail`), `503` (index absent, sur `/search`).

### `POST /search`

```bash
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" \
     -d '{"query": "Julius Randle playoffs defense", "k": 3}'
```
```json
[{"text": "MG MN Randle has been a revelation…", "source": "Reddit 1.pdf",
  "score": 0.83, "title": "Who are teams in the playoffs that have impressed you ?"}]
```

Postman : importer `http://localhost:8000/openapi.json` (Import → Link) pour générer la collection.

---

## 5. Évaluation

```bash
python evaluation/evaluate_ragas.py --system baseline   # mesure AVANT (prototype)
python evaluation/evaluate_ragas.py --system agent      # mesure APRÈS
python evaluation/compare_results.py                     # tableaux + graphiques → docs/rapport.md
```

- Le jeu de test (`evaluation/test_cases.json`) contient **36 questions** en 6 catégories : simples, complexes, bruitées, textuelles, mixtes (texte + chiffres) et hors périmètre. Les références chiffrées ont été calculées directement dans la base. Par défaut, l'évaluation garde **3 questions par catégorie (18)** ; `--per-category 0` les reprend toutes.
- Le juge RAGAS est `mistral-medium-latest`, un modèle différent du générateur (`mistral-small-latest`) pour limiter l'auto-complaisance. Ses sorties sont contraintes par le schéma JSON de chaque métrique (`Mode.JSON_SCHEMA`, température 0,1), ce qui évite les réponses qui bouclent jusqu'à la limite de tokens.
- Coût indicatif : 18 questions × (1 réponse + environ 10 appels juge) par système, soit quelques minutes avec `--concurrency 4` (défaut). Le nombre d'appels juge en échec est affiché en fin de run et écrit dans `*_summary.json` (`judge_errors`). `--pause` et `--concurrency` règlent le débit.
- Options : `--per-category N`, `--categories simple mixte`, `--ids SIM-01 HP-02`, `--limit 5` (essai rapide), `--responses <fichier>` (re-noter sans régénérer), `--skip-ragas`.
- Les sorties vont dans `evaluation/results/` : réponses brutes (`*_responses.jsonl`), scores par question (`*_scores.csv`) et synthèse (`*_summary.json`).

Détail des métriques, des seuils cibles et de leur interprétation : [`docs/rapport.md`](docs/rapport.md) §3.

---

## 6. Suivi avec Pydantic Logfire

1. Créer un projet sur https://logfire.pydantic.dev, puis générer un *write token* (Settings → Write tokens).
2. Le renseigner dans `.env` : `LOGFIRE_TOKEN=...`.
3. Lancer n'importe quel script, l'API ou l'UI : les traces apparaissent dans l'onglet *Live*.

Ce qu'on y voit pour **chaque question** (une trace = un arbre de spans) :

```
agent sportsee  (question)                        3.1 s
├─ sportsee_agent run  (Pydantic AI)
│  ├─ chat mistral-small-latest   tokens in/out, coût
│  ├─ running tool: query_nba_stats
│  │  └─ tool sql   sql_attempt_1, row_count
│  │     ├─ chat mistral-small-latest  (génération SQL)
│  │     └─ SELECT … FROM player_season_stats   (requête SQL exécutée)
│  ├─ running tool: search_reports
│  │  └─ retrieval faiss  scores, sources
│  └─ chat mistral-small-latest   (synthèse finale)
```

Pendant l'indexation, on voit aussi les étapes `1. extraction`, `2. nettoyage`, … et pendant
l'évaluation une span par cas de test (`cas de test SIM-01`, catégorie, système).

**Sans token**, rien ne sort de la machine. Les mêmes événements sont écrits en JSON, une ligne par
événement, dans `logs/<service>.jsonl` (exploitable avec pandas ou `grep`).

**Suivre les performances dans le temps** : lancer `evaluate_ragas.py --system agent` après chaque
changement (prompt, modèle, données). Chaque exécution laisse un `*_summary.json` horodaté et des spans
`évaluation agent` dans Logfire, filtrables par date. Le rapport (§6) propose un rituel de monitoring.

---

## 7. Structure du dépôt

```
P10_DSML/
├── README.md                 ← ce fichier
├── requirements.txt          ← dépendances figées (uniquement celles utilisées)
├── requirements-dev.txt      ← + pytest
├── env.example               ← modèle du fichier .env
├── inputs/                   ← données sources : 4 PDF Reddit + Excel NBA
├── rag/                      ← cœur du système (package Python)
│   ├── config.py             ← paramètres typés (.env), validés au démarrage
│   ├── observability.py      ← logs JSON + Logfire
│   ├── schemas.py            ← tous les modèles Pydantic (contrats de données)
│   ├── extraction.py         ← OCR des PDF                      ┐
│   ├── preprocessing.py      ← nettoyage + chunking             │ préparation
│   ├── enrichment.py         ← métadonnées par agent Pydantic AI│ des données
│   ├── embeddings.py         ← embeddings Mistral               ┘
│   ├── vector_store.py       ← index FAISS (création, chargement, recherche)
│   ├── llm.py                ← clients Mistral (SDK, Pydantic AI, LangChain)
│   ├── rag_pipeline.py       ← chaîne du prototype rejouée (baseline)
│   ├── sql_tool.py           ← Tool LangChain SQL (NL→SQL, few-shot, garde-fous)
│   ├── agent.py              ← agent Pydantic AI (tools RAG + SQL)
│   └── service.py            ← point d'entrée commun (API, UI, évaluation)
├── scripts/
│   ├── build_index.py        ← pipeline de préparation → index FAISS
│   └── load_excel_to_db.py   ← pipeline d'ingestion Excel → SQLite
├── database/schema.sql       ← schéma relationnel (teams, players, stats, matches, reports)
├── evaluation/
│   ├── test_cases.json       ← 36 cas de test catégorisés avec références
│   ├── evaluate_ragas.py     ← évaluation RAGAS automatisée
│   ├── compare_results.py    ← comparatif avant/après, graphiques
│   └── results/              ← résultats horodatés
├── api/main.py               ← API REST FastAPI
├── app/MistralChat.py        ← interface Streamlit
├── tests/                    ← tests automatisés (sans appel API)
├── docs/
│   ├── rapport.md            ← rapport de mise en place et d'évaluation
│   ├── database.md           ← schéma et requêtes types
│   └── img/                  ← graphiques générés
├── vector_db/                ← index du prototype (conservé pour la mesure « avant »)
├── vector_db_v2/             ← nouvel index (généré par build_index.py)
└── legacy/prototype/         ← code d'origine archivé
```

---

## 8. Méthodologie RAG

1. **Extraction** : les PDF sont des captures d'écran sans couche texte. Chaque page est rendue en image (×2) puis lue par EasyOCR (français + anglais). Le résultat est mis en cache.
2. **Nettoyage** : suppression de l'interface Reddit (menus, boutons, compteurs de votes, publicités, URL, en-têtes répétés). On conserve environ 70 % du texte, réorganisé en « un commentaire = un paragraphe, préfixé par son auteur ».
3. **Enrichissement** : un agent Pydantic AI extrait des métadonnées typées (`PostMetadata` : titre, équipes, joueurs, sujet). Les codes d'équipe inventés par le LLM sont filtrés par validation.
4. **Chunking** : découpage récursif (1200 caractères, chevauchement de 150) selon paragraphes, puis phrases, puis mots. Le titre du fil est préfixé à chaque chunk avant l'embedding, pour qu'un commentaire isolé garde son contexte.
5. **Embeddings et index** : `mistral-embed` par lots, avec nouvelle tentative et délai croissant. Aucun vecteur nul n'est accepté (le prototype en insérait en silence). Index FAISS `IndexFlatIP` sur vecteurs normalisés, soit une similarité cosinus exacte, adaptée à un corpus d'environ 100 chunks.
6. **Données chiffrées** : elles ne passent plus par le RAG. L'Excel est validé ligne à ligne (`PlayerStatsRow` : types, bornes, cohérences) puis chargé en SQLite.
7. **Agent** : Pydantic AI orchestre deux tools. `query_nba_stats` génère le SQL avec LangChain (sortie structurée `SQLGeneration` et 10 exemples few-shot), l'exécute en lecture seule et corrige une fois en cas d'erreur. `search_reports` fait la recherche FAISS. La sortie `AgentAnswer` est validée, puis un contrôle vérifie que chaque chiffre cité provient d'un résultat de tool. Sinon, le modèle doit corriger sa réponse.

Choix détaillés et justifications : [`docs/rapport.md`](docs/rapport.md) §2.

---

## 9. Tests

```bash
pip install -r requirements-dev.txt
pytest
```
Les 32 tests tournent **sans clé API** : schémas Pydantic, nettoyage OCR, ingestion réelle de l'Excel,
garde-fous SQL (DROP, UPDATE et multi-requêtes refusés ; base en lecture seule), agent piloté par un
modèle simulé (routage, refus d'un chiffre inventé), métriques d'évaluation.

---

## 10. Dépannage

| Symptôme | Cause / solution |
|---|---|
| `MISTRAL_API_KEY absente` | Copier `env.example` en `.env` et renseigner la clé |
| `Index introuvable dans vector_db_v2` | Lancer `python scripts/build_index.py` |
| `Base … absente` | Lancer `python scripts/load_excel_to_db.py` |
| EasyOCR : `CERTIFICATE_VERIFY_FAILED` au premier lancement | Le téléchargement des modèles OCR est bloqué (proxy d'entreprise). Changer de réseau, ou utiliser `--reuse-legacy-ocr` |
| Erreurs `429` pendant l'évaluation | Limite de débit Mistral : `--concurrency 1 --pause 3` |
| Évaluation lente, `RAGAS … échoué … max_tokens length limit` | Le juge boucle jusqu’à la limite : baisser `JUDGE_MAX_TOKENS` (défaut 2048) pour échouer vite |
| Rien dans Logfire | Vérifier `LOGFIRE_TOKEN` dans `.env` (sinon les logs sont seulement dans `logs/`) |

---

## 11. Glossaire

| Terme | Explication simple |
|---|---|
| **RAG** | *Retrieval-Augmented Generation* : on cherche d'abord des passages pertinents, puis le LLM rédige sa réponse à partir de ces passages |
| **Chunk** | Morceau de texte (environ 1200 caractères) indexé individuellement |
| **Embedding** | Représentation numérique d'un texte. Deux textes proches ont des embeddings proches |
| **FAISS** | Bibliothèque de recherche rapide d'embeddings similaires |
| **Agent / tool** | Le LLM peut appeler des fonctions (« tools ») : ici la base SQL ou la recherche de texte |
| **Few-shot** | Exemples question → SQL donnés au LLM pour l'aider à écrire des requêtes correctes |
| **RAGAS** | Framework qui note automatiquement un RAG avec un LLM « juge » |
| **Pydantic** | Bibliothèque qui vérifie que les données ont la bonne forme (types, bornes) |
| **Logfire** | Outil de visualisation des traces d'exécution (chaque étape, sa durée, ses entrées/sorties) |
| **TS%** | *True Shooting %* : efficacité au tir qui tient compte des 3 points et des lancers francs |
