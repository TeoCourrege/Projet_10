# Rapport de mise en place et d'évaluation du système RAG — SportSee

**Projet** : fiabilisation de l'assistant IA d'analyse de performance NBA
**Destinataire** : Sarah, Data Scientist (équipe R&D)
**Périmètre** : audit du prototype, préparation des données, Tool SQL, évaluation RAGAS avant/après

> Les tableaux et graphiques de la section 4 sont générés par `evaluation/compare_results.py` à partir
> des fichiers de `evaluation/results/`. Les passages marqués **[À compléter]** demandent les chiffres
> obtenus à l'exécution.

---

## Résumé

- **Problème** : le prototype répond mal aux questions chiffrées (« meilleur % à 3 points », « comparaison de rebonds »). Les statistiques Excel avaient été converties en texte puis découpées en morceaux : un classement sur 569 joueurs ne peut pas se reconstituer à partir de 5 fragments de tableau.
- **Solution** : les chiffres passent par une **base SQL** interrogée par un Tool NL→SQL. Le texte (discussions Reddit) passe par un RAG **nettoyé**. Un **agent** choisit l'outil adapté à chaque question et chaque chiffre cité est contrôlé.
- **Fiabilité** : validation Pydantic à chaque étape, base en lecture seule, traces Logfire, 32 tests automatisés.
- **Résultats** : **[À compléter]** (ex. « la factual correctness passe de X à Y sur les questions chiffrées ; l'agent refuse correctement Z % des questions hors périmètre »).
- **Limite principale** : les données ne contiennent **que des totaux de saison**. Les questions métier sur les 5 derniers matchs ou le split domicile/extérieur restent impossibles tant qu'aucun flux match par match n'est intégré (recommandation n°1).

---

## 1. Audit du prototype

### 1.1 Architecture d'origine

`indexer.py` charge tous les fichiers de `inputs/` (PDF via OCR, Excel via `df.to_string()`), découpe en
chunks de 1500 caractères, calcule les embeddings `mistral-embed` et construit un index FAISS.
`MistralChat.py` (Streamlit) récupère les 5 chunks les plus proches et les envoie à `mistral-small` avec un
prompt unique.

### 1.2 Constats

| # | Constat | Gravité | Conséquence |
|---|---|---|---|
| A1 | L'Excel est aplati en texte : 143 chunks de tableau sur 302, plus 27 chunks de la feuille « Analyse Vide » (vide) | **Critique** | Agrégations, classements et filtres impossibles. Les chunks de chiffres saturent le top-5 au détriment du texte |
| A2 | Aucune donnée par match ni domicile/extérieur dans la source | **Critique (données)** | Les exemples de questions de la demande (« 5 derniers matchs », « domicile/extérieur ») sont sans réponse possible |
| A3 | Prompt « répondre aux fans en animant le débat », sans consigne d'ancrage dans les sources | Élevée | Encourage les réponses inventées ou opinionnées |
| A4 | OCR brut : menus Reddit, publicités, compteurs de votes, URL représentent environ 30 % du texte | Élevée | Embeddings dilués, chunks sans contenu utile |
| A5 | En cas d'échec d'un lot d'embeddings, des **vecteurs nuls** sont insérés en silence | Élevée | Index corrompu sans alerte |
| A6 | Aucune validation des entrées/sorties, aucun test, aucune évaluation | Élevée | Pas de mesure objective, régressions invisibles |
| A7 | SDK `mistralai==0.4.2` obsolète, paquets inutiles (`streamlit-feedback`, `python-docx`, `requests`, `PyPDF2`…), README citant des fichiers inexistants | Moyenne | Environnement non reproductible |
| A8 | Erreurs dans les données : en-tête `3PM` lu comme `15:00:00`, dictionnaire de données erroné (« par match » au lieu de totaux, « minutes après 15:00 »), suffixes « Jr, » | Moyenne | Interprétation fausse des colonnes, y compris par un LLM qui lirait le dictionnaire |
| A9 | Blocs `except` en double et code mort dans `vector_store.py`, logs non structurés | Faible | Maintenance |

Le code d'origine est archivé dans `legacy/prototype/`. Son comportement est rejoué à l'identique par
`rag/rag_pipeline.py` (même index, même prompt, même k, même modèle) : c'est la **baseline** de l'évaluation.

---

## 2. Mise en place

### 2.1 Environnement reproductible

- Python 3.12, `requirements.txt` figé et limité aux paquets importés par le code (vérifié par analyse des imports et installation dans un environnement vierge ; résolution validée pour Windows).
- Configuration typée (`rag/config.py`, pydantic-settings) : une valeur incohérente, par exemple un chevauchement supérieur ou égal à la taille de chunk, bloque le démarrage.
- Organisation modulaire : un module par responsabilité (`rag/`), des scripts d'entrée fins (`scripts/`, `evaluation/`, `api/`, `app/`) et un point d'accès unique `rag/service.py`.

### 2.2 Pipeline de préparation des données (`scripts/build_index.py`)

| Étape | Implémentation | Validation |
|---|---|---|
| Extraction | Rendu PyMuPDF ×2 + EasyOCR fr/en, cache disque | `RawDocument` |
| Nettoyage | Règles ciblées sur l'interface Reddit : en-têtes de page, pieds avec URL, blocs sponsorisés, boutons, compteurs, marqueurs de temps (qui servent à repérer l'auteur de chaque commentaire) | `CleanDocument` (rejeté si moins de 200 caractères utiles) |
| Enrichissement | Agent **Pydantic AI** avec `output_type=PostMetadata` : titre, date, équipes, joueurs, sujet | Pydantic AI renvoie l'erreur au LLM tant que la sortie n'est pas valide. Les codes d'équipe hors des 30 franchises sont filtrés |
| Chunking | `RecursiveCharacterTextSplitter` 1200 / 150 (paragraphe → phrase → mot), titre préfixé à l'embedding | `Chunk` (longueur minimale) |
| Embeddings | `mistral-embed` par lots de 32, 5 tentatives avec délai croissant | Forme, valeurs finies, aucun vecteur nul |
| Index | FAISS `IndexFlatIP` sur vecteurs normalisés (cosinus exact) | Cohérence nombre de vecteurs / nombre de chunks au chargement |

**Justification des choix** :
- *Retriever dense FAISS exact* : avec environ 100 chunks, une recherche exhaustive prend moins d'une milliseconde. Un index approximatif (IVF, HNSW) n'apporterait que de l'imprécision. Le cosinus sur vecteurs normalisés est la mesure attendue par `mistral-embed`.
- *Chunks de 1200 caractères* : un commentaire Reddit fait entre 200 et 1000 caractères. 1200 regroupe 1 à 3 commentaires d'un même fil sans mélanger les sujets. Le chevauchement de 150 évite de couper une idée.
- *Titre préfixé* : un commentaire isolé (« Randle has been a revelation ») ne mentionne pas le sujet du fil. Le titre restaure ce contexte pour la recherche.
- *L'Excel sort du RAG* : la recherche par similarité sert à trouver des passages, pas à trier ou agréger 569 lignes. C'est le rôle d'une base SQL.

### 2.3 Base de données et ingestion (`scripts/load_excel_to_db.py`)

Schéma SQLite `teams`, `players`, `stats`, `matches`, `reports`, plus une vue `player_season_stats`, avec
clés primaires et étrangères et contraintes `CHECK`. Détail dans [`database.md`](database.md).
Chaque ligne Excel est validée par `PlayerStatsRow` :
- **règles bloquantes** : types, bornes (pourcentages entre 0 et 100, âge entre 17 et 50, au plus 82 matchs), `W + L = GP`, réussis ≤ tentés, code équipe connu ;
- **règle d'avertissement** : `OREB + DREB = REB`, fausse pour 206 joueurs avec un écart de ±8 au maximum. Il s'agit d'une incohérence de la source, signalée sans rejet.

L'insertion est transactionnelle (tout ou rien). Des contrôles post-chargement vérifient les comptages,
les clés étrangères et l'absence d'orphelins. Résultat : 569/569 joueurs chargés, 0 rejet.

*Pourquoi SQLite* : zéro installation, un fichier unique, l'ouverture en lecture seule (`mode=ro`) est
garantie par le moteur. Le code passe par SQLAlchemy : migrer vers PostgreSQL revient à changer l'URL,
avec un rôle `SELECT` seul sur la vue.

### 2.4 Tool SQL (`rag/sql_tool.py`)

- Prompt avec un **schéma documenté à la main** (unités, totaux vs moyennes, données absentes) plutôt que le schéma brut de `SQLDatabase` : le LLM doit savoir que `pts` est un total et que « par match » se calcule par `pts / gp`.
- **10 exemples few-shot** couvrant top-N, ratio par match, agrégat d'équipe, comparaison, filtres multicritères, moyenne pondérée et 2 cas impossibles (domicile/extérieur, 5 derniers matchs). Tous sont exécutés dans les tests.
- **Sortie structurée** `SQLGeneration(answerable, sql, explanation)` : le LLM peut déclarer qu'une question est sans réponse au lieu de forcer une requête fausse.
- **Garde-fous** : une seule instruction `SELECT`/`WITH`, mots-clés de modification refusés, `LIMIT` imposé, base ouverte en lecture seule (conformément à la note de sécurité de la documentation LangChain).
- **Récupération d'erreur** : une requête qui échoue est renvoyée une fois au LLM avec le message SQLite.
- Exposé à la fois comme `StructuredTool` LangChain (`as_langchain_tool()`) et comme tool de l'agent.

### 2.5 Agent (`rag/agent.py`)

Agent **Pydantic AI** (`mistral-small-latest`) avec deux tools, `query_nba_stats` et `search_reports`. Les
instructions décrivent le contenu de chaque source et ce qui n'existe pas. La sortie `AgentAnswer`
(réponse, `answerable`, sources) est validée par Pydantic puis par un **validateur métier** : tout chiffre
significatif de la réponse (décimal ou entier ≥ 100) doit apparaître dans un résultat de tool. Sinon, le
modèle reçoit l'instruction de corriger, une fois. Une réponse chiffrée produite sans aucun appel de tool est
rejetée.

*Pourquoi Pydantic AI plutôt qu'un agent LangChain* : sortie typée native, validateurs avec nouvelle
tentative automatique, injection de dépendances qui permet de tester avec un modèle simulé (`FunctionModel`),
et instrumentation Logfire native. LangChain reste utilisé là où il apporte le plus : utilitaire
`SQLDatabase`, prompts few-shot, sortie structurée du générateur SQL.

### 2.6 Observabilité

- **Logs structurés** : console lisible et fichier `logs/<service>.jsonl` (une ligne JSON par événement, avec champs métier : nombre de lignes rejetées, requête SQL, scores de similarité…).
- **Logfire** : spans manuelles pour chaque étape (extraction, nettoyage, chunking, embeddings, retrieval, SQL, cas de test) et instrumentation automatique de Pydantic AI (prompts, appels de tools, tokens), des requêtes HTTP vers Mistral, de SQLAlchemy (SQL exécuté) et de FastAPI. Voir README §6.

---

## 3. Méthodologie d'évaluation

### 3.1 Jeu de test

36 questions dans `evaluation/test_cases.json`, validées par le modèle `TestCase`.

| Catégorie | n | Ce qu'elle teste | Justification métier |
|---|---|---|---|
| `simple` | 6 | Une statistique d'un joueur | Besoin le plus fréquent d'un analyste en préparation de match |
| `complexe` | 8 | Classements avec seuil, agrégats d'équipe, comparaisons, ratios | Questions d'aide à la décision (« qui est le plus adroit à volume égal ? ») |
| `bruite` | 6 | Fautes, abréviations, surnoms (« wemby », « Ant »), franglais, anglais | Questions tapées vite sur mobile en bord de terrain |
| `textuel` | 6 | Contenu des fils Reddit | Perception publique, narratifs autour des joueurs |
| `mixte` | 5 | Opinion Reddit **et** chiffre de la base | Confronter le ressenti à la donnée (« les fans le jugent décisif : que disent ses stats ? ») |
| `hors_perimetre` | 5 | 5 derniers matchs, domicile/extérieur, autre saison, playoffs, score | Un assistant qui invente un chiffre est pire qu'un assistant qui dit « je ne sais pas » |

Les **références chiffrées** ont été calculées par requêtes directes sur la base (pas par un LLM). Les
références textuelles ont été rédigées à partir des textes OCR nettoyés.

### 3.2 Métriques et justification

| Métrique | Question à laquelle elle répond | Pourquoi elle | Cible |
|---|---|---|---|
| **Faithfulness** | Les affirmations de la réponse sont-elles soutenues par les contextes récupérés ? | Mesure directe de l'hallucination, le risque n°1 pour un coach qui prend une décision | ≥ 0,80 |
| **Answer relevancy** | La réponse traite-t-elle la question (et non une question voisine) ? | Détecte les réponses à côté ou trop générales (fréquent avec le prompt « débat ») | ≥ 0,80 |
| **Context precision** (avec référence) | Les passages utiles sont-ils classés en tête ? | Qualité du retriever. Un bon passage en 5e position est souvent ignoré | ≥ 0,70 |
| **Context recall** | Les contextes contiennent-ils tous les éléments de la réponse attendue ? | Identifie si l'échec vient de la **récupération** (rappel faible) ou de la **génération** | ≥ 0,70 |
| **Factual correctness** (F1) | Les faits de la réponse correspondent-ils à ceux de la référence ? | Seule métrique qui compare à la vérité terrain : un système fidèle à un mauvais contexte reste faux | ≥ 0,60 |
| Routage correct | L'agent a-t-il appelé le bon outil ? | Diagnostique les erreurs d'orchestration indépendamment du LLM | ≥ 0,90 |
| Refus correct | Sur les cas hors périmètre, le système refuse-t-il ? | Robustesse face aux questions impossibles | ≥ 0,90 |
| Latence, taux d'erreur | Expérience utilisateur, stabilité | Un assistant de bord de terrain doit répondre en quelques secondes | — |

*Pourquoi ces seuils* : 0,8 pour la fidélité et la pertinence, car en dessous, une réponse sur cinq contient
une affirmation non soutenue, ce qui est inacceptable pour une aide à la décision. 0,7 pour le retrieval, car
le LLM tolère un peu de bruit dans les contextes. 0,6 pour la factual correctness, car cette métrique
pénalise aussi les reformulations et les détails absents de la référence (elle est structurellement plus
basse).

*Métriques écartées* : BLEU / ROUGE (recouvrement lexical, inadapté à des réponses reformulées) ;
`NoiseSensitivity` (redondante avec faithfulness + context precision sur un si petit corpus) ;
`ContextEntityRecall` (le jeu bruité contient des surnoms qui fausseraient l'appariement d'entités) ;
métriques d'agent RAGAS (`ToolCallAccuracy`) remplacées par la métrique de routage, plus lisible et
déterministe.

### 3.3 Protocole

- Mêmes questions (3 par catégorie, 18 au total), même juge (`mistral-medium-latest`, température 0,1, sortie contrainte par schéma JSON), même implémentation de métriques (`ragas.metrics.collections`, v0.4) pour les deux systèmes.
- Juge différent et plus puissant que le générateur (`mistral-small`), pour limiter le biais d'auto-évaluation.
- Pour l'agent, les **résultats SQL** sont fournis comme `retrieved_contexts` : la faithfulness mesure donc aussi la fidélité aux chiffres de la base.
- Faithfulness et métriques de contexte ne sont pas calculées quand aucun contexte n'existe (refus direct) : elles apparaissent en `n/a` et ne sont pas comptées comme 0.
- Les réponses brutes sont sauvegardées et peuvent être re-notées (`--responses`) sans régénération, par exemple pour changer de juge.

---

## 4. Résultats

<!-- RESULTS:START -->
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
<!-- RESULTS:END -->

### 4.1 Interprétation

**[À compléter avec les chiffres]** Grille de lecture :

- **Questions chiffrées (`simple`, `complexe`, `bruite`)** : c'est là que l'écart attendu est le plus fort. Pour la baseline, un context recall faible indique que les chunks de tableau ne contenaient pas la bonne ligne ; une faithfulness correcte avec une factual correctness faible signifie que le LLM répète fidèlement un contexte faux ou incomplet. Pour l'agent, une factual correctness faible malgré un routage correct pointe une **erreur de traduction NL→SQL** : consulter la colonne `sql` du CSV.
- **`textuel`** : les deux systèmes utilisent le RAG. L'écart mesure l'effet du **nettoyage OCR** et du titre préfixé. Un écart faible ou négatif est possible : le corpus est petit et la baseline récupère aussi des passages Reddit.
- **`mixte`** : vérifier que le routage vaut `both`. Un appel au seul SQL donne une réponse factuellement juste mais incomplète (context recall plus bas).
- **`hors_perimetre`** : le refus correct est l'indicateur clé. Une baseline qui « répond » ici invente ou détourne la question.
- **Latence** : l'agent fait plus d'appels LLM (choix de l'outil, génération SQL, synthèse). Un surcoût de quelques secondes est attendu et doit être mis en balance avec le gain de justesse.

### 4.2 Lecture métier

**[À compléter]** Formuler pour un coach. Exemple : « Sur les questions de classement et de comparaison, le
prototype donnait la bonne réponse X fois sur 14, l'assistant actuel Y fois sur 14. Les questions sur les
derniers matchs reçoivent désormais une réponse honnête (“donnée non disponible”) au lieu d'un chiffre
inventé. »

---

## 5. Tests de robustesse

| Scénario | Comment il est testé | Pourquoi (usage métier) |
|---|---|---|
| Entrées bruitées (fautes, argot, surnoms, langue) | Catégorie `bruite` (6 cas) | Saisie rapide sur mobile, staff international |
| Questions impossibles | Catégorie `hors_perimetre` (5 cas), métrique de refus | Éviter qu'un staff prépare un match sur un chiffre inventé |
| Mélange texte + chiffres | Catégorie `mixte` (5 cas), routage `both` | Confronter perception (médias, fans) et performance réelle |
| Injection / SQL destructeur | `tests/test_ingestion_and_sql.py` : DROP, UPDATE, multi-instructions, PRAGMA, CTE + DELETE refusés ; écriture impossible sur la base | Le SQL est généré par un modèle à partir d'un texte libre |
| Chiffre inventé par le LLM | `tests/test_agent.py` : un chiffre absent des résultats de tool déclenche une correction ; une réponse chiffrée sans tool est rejetée | Garantie d'ancrage indépendante de la qualité du modèle |
| Entrées invalides | `RAGRequest` (longueur, caractères), API → `422` | Robustesse de l'API |
| Données sources dégradées | `PlayerStatsRow` (bornes, cohérences), rapport des lignes rejetées | Les exports d'autres clubs n'auront pas la même qualité |
| Panne d'un composant | Index ou base absente → l'agent continue avec l'autre tool ; erreur LLM → `RAGResponse.error`, HTTP 502 | Dégradation contrôlée plutôt que plantage |

---

## 6. Suivi dans le temps et monitoring

- **Évaluation de non-régression** : relancer `evaluate_ragas.py --system agent` à chaque changement de prompt, de modèle, de données ou de dépendance. Chaque exécution produit un `*_summary.json` horodaté et versionné, ce qui donne l'historique des scores.
- **Logfire au quotidien** : tableau de bord avec latence p95 par endpoint, taux d'erreur, répartition des tools appelés, tokens consommés par jour (coût), et requêtes SQL en erreur (spans `tool sql` avec `sql_attempt_2`, signe d'une première tentative ratée). Une alerte peut être posée sur le taux d'erreur ou la latence.
- **Rituel proposé** : revue hebdomadaire de 15 minutes. On regarde les traces des questions où `answerable=false`, ce qui révèle des besoins de données non couverts. On ajoute au jeu de test les vraies questions mal traitées. Une fois par mois, on relance l'évaluation complète et on compare au mois précédent.
- **Retour utilisateur** : ajouter un pouce haut / bas dans l'UI, journalisé avec l'identifiant de trace Logfire, pour relier la satisfaction réelle aux scores RAGAS.

---

## 7. Limites et biais de l'évaluation

1. **LLM juge** : les métriques RAGAS sont produites par un LLM. Elles varient d'une exécution à l'autre (quelques points) et dépendent du modèle juge : changer de juge peut décaler tous les scores. Les comparaisons ne sont valides qu'à juge constant. Mistral juge Mistral : le biais d'auto-préférence est atténué (modèle différent) mais pas éliminé.
2. **Taille de l'échantillon** : 18 questions évaluées (3 par catégorie, sur 36 disponibles). Une question représente 33 points de moyenne dans sa catégorie : seuls les écarts importants sont interprétables. Il faudrait au moins 100 questions, idéalement issues de vrais utilisateurs.
3. **Références rédigées par l'auteur du système** : risque de biais de confirmation (questions formulées comme le système les comprend). Les catégories bruitée et hors périmètre limitent ce biais sans le supprimer.
4. **Couverture du NL→SQL** : les ambiguïtés métier ne sont résolues que par les conventions du prompt. Par exemple, « meilleur % à 3 points » dépend du seuil de tentatives retenu ; un joueur transféré est rattaché uniquement à sa dernière équipe (les totaux par équipe en sont faussés) ; les noms accentués (« Jokić ») nécessitent une recherche approximative. Une question correcte en langage naturel peut produire un SQL valide mais sémantiquement faux, que RAGAS ne détecte que via la factual correctness.
5. **Applicabilité des métriques aux contextes SQL** : context precision et context recall ont été conçus pour des passages de texte. Appliqués à un tableau SQL de 1 à 5 lignes, ils sont souvent binaires (0 ou 1).
6. **Heuristique de refus** : pour la baseline (pas de champ `answerable`), le refus est détecté par expressions régulières. Un refus formulé autrement compte comme un échec.
7. **Sensibilité au corpus et au modèle** : le nettoyage OCR est calibré sur l'interface Reddit française capturée en juin 2025. Un autre site ou une autre langue d'interface demanderait d'adapter les règles. Le changement de modèle générateur affecte surtout le routage et le SQL : c'est pourquoi le routage est mesuré séparément. Le corpus textuel (4 fils, environ 100 chunks) est trop petit pour juger la qualité du retriever à l'échelle d'un club (des milliers de rapports).
8. **Données** : une seule saison, saison régulière seulement, sans données par match. Les opinions Reddit ne sont pas des rapports d'analystes : leur valeur métier réelle est limitée.

---

## 8. Recommandations

| Priorité | Recommandation | Effort | Impact |
|---|---|---|---|
| 1 | **Intégrer un flux match par match** (box scores : `matches` + `player_game_stats`). Le schéma est prêt. C'est la condition pour répondre aux questions « N derniers matchs » et « domicile/extérieur » | Moyen | Très élevé |
| 2 | Agrandir le jeu de test à 100+ questions issues des coachs, avec double annotation des références | Faible | Élevé |
| 3 | Brancher l'évaluation en CI (sous-échantillon de 10 questions à chaque PR, complet chaque nuit) avec seuils bloquants | Faible | Élevé |
| 4 | Remplacer les opinions Reddit par les vrais rapports d'analystes et de préparateurs du club ; ajouter un filtrage par métadonnées (équipe, joueur, date) au retriever | Moyen | Élevé |
| 5 | Table d'alias de joueurs (surnoms, sans accents) injectée dans le Tool SQL pour fiabiliser les questions bruitées | Faible | Moyen |
| 6 | Sélection dynamique des exemples few-shot par similarité (`SemanticSimilarityExampleSelector`) quand leur nombre dépassera environ 20 | Faible | Moyen |
| 7 | Retrieval hybride (BM25 + dense) et re-ranking quand le corpus dépassera quelques milliers de chunks | Moyen | Moyen |
| 8 | Passage à PostgreSQL avec un rôle `SELECT` sur la vue pour le déploiement multi-clubs (un schéma par club) | Moyen | Moyen |
| 9 | Retour utilisateur (pouce haut / bas) relié aux traces Logfire, et tableau de bord coût / latence | Faible | Moyen |

---

## Annexe — Liste des cas de test

Voir `evaluation/test_cases.json` (identifiant, catégorie, question, référence, outil attendu).
