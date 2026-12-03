# Base de données SportSee

Base SQLite (`database/nba.db`), construite par `scripts/load_excel_to_db.py` à partir de
`inputs/regular NBA.xlsx`. Le DDL de référence est dans [`database/schema.sql`](../database/schema.sql).

## Schéma relationnel

```mermaid
erDiagram
    teams ||--o{ players : "emploie"
    players ||--o{ stats : "a des statistiques"
    teams ||--o{ matches : "reçoit (home_team)"
    teams ||--o{ matches : "se déplace (away_team)"

    teams {
        TEXT code PK "OKC, BOS…"
        TEXT name "Oklahoma City Thunder"
    }
    players {
        INTEGER player_id PK
        TEXT name
        TEXT team_code FK
        INTEGER age
    }
    stats {
        INTEGER player_id PK,FK
        TEXT season PK "2024-25"
        TEXT season_type PK "regular"
        INTEGER gp "matchs joués"
        INTEGER pts "total saison"
        REAL three_pct "0-100"
        REAL ts_pct "0-100"
        TEXT autres "~40 colonnes"
    }
    matches {
        INTEGER match_id PK
        DATE game_date
        TEXT home_team FK
        TEXT away_team FK
        INTEGER home_score
        INTEGER away_score
    }
    reports {
        INTEGER report_id PK
        TEXT source_file UK
        TEXT title
        TEXT topic
        TEXT teams_mentioned "JSON"
        TEXT players_mentioned "JSON"
        TEXT content
    }
```

| Table / vue | Lignes | Rôle |
|---|---|---|
| `teams` | 30 | Référentiel des franchises (feuille « Equipe ») |
| `players` | 569 | Un joueur, son équipe (la dernière de la saison) et son âge |
| `stats` | 569 | Statistiques de saison. Clé `(player_id, season, season_type)` : prête pour plusieurs saisons et les playoffs |
| `matches` | **0** | Prête pour un flux match par match. **Vide** : l'Excel ne contient que des agrégats de saison |
| `reports` | 4 | Fils Reddit nettoyés + métadonnées extraites par l'agent d'enrichissement |
| `player_season_stats` (vue) | 569 | Jointure `players` + `teams` + `stats` : c'est la table que le Tool SQL interroge (pas de jointure à générer pour le LLM) |

### Clés et contraintes
- Clés étrangères `players.team_code → teams.code`, `stats.player_id → players.player_id`, `matches.home_team/away_team → teams.code`. Elles sont activées (`PRAGMA foreign_keys = ON`) et vérifiées après le chargement (`PRAGMA foreign_key_check`).
- `CHECK` métier : `w + l = gp`, tirs réussis ≤ tirs tentés, `home_team <> away_team`, âge entre 17 et 50.
- Unicité `(name, team_code)` sur `players` et `source_file` sur `reports`.

## Conventions sur les données (à connaître pour interpréter les chiffres)

| Colonne(s) | Signification |
|---|---|
| `pts, reb, ast, fgm, fga, three_pm, three_pa, ftm, fta, oreb, dreb, stl, blk, tov, pf, dd2, td3, poss` | **Totaux** sur la saison. « Par match » = total / `gp` |
| `min` | Minutes **moyennes** par match |
| `*_pct` | Pourcentages sur une échelle 0-100 (`three_pct = 39.7` = 39,7 %) |
| `off_rtg, def_rtg, net_rtg` | Points marqués / encaissés / différentiel pour 100 possessions |
| `w, l` | Victoires / défaites de l'équipe dans les matchs joués par le joueur |

### Corrections apportées à l'ingestion
1. **En-tête `3PM` corrompu** : Excel avait converti « 3PM » en heure `15:00:00`, et le dictionnaire de données l'interprétait à tort comme « minutes jouées après 15:00 ». La colonne est restaurée en `three_pm`.
2. **Le dictionnaire de données dit « par match »** pour `PTS`, `FGM`, etc. C'est faux : les valeurs sont des totaux (2485 points pour SGA = 32,7 × 76 matchs).
3. **Suffixes de noms** : « Jaren Jackson Jr, » devient « Jaren Jackson Jr. » (25 joueurs concernés).
4. **Incohérence de la source** : pour 206 joueurs, `OREB + DREB ≠ REB`, avec un écart de ±8 au maximum. Ces lignes sont conservées et signalées en avertissement : rejeter 36 % des joueurs serait pire que l'écart lui-même.
5. Les colonnes vides 46 à 53 de la feuille et les feuilles de synthèse (« Analyse », « Analyse Vide ») ne sont pas ingérées. Les totaux d'équipe de la feuille « Analyse » servent de contrôle : DET = 10292 points.

## Exemples de requêtes types

```sql
-- Meilleur % à 3 points avec un volume minimal (évite les 1/1 = 100 %)
SELECT player, team_code, three_pct, three_pm, three_pa
FROM player_season_stats WHERE three_pa >= 300 ORDER BY three_pct DESC LIMIT 5;

-- Moyennes par match de deux joueurs (comparaison)
SELECT player, ROUND(pts*1.0/gp,1) AS pts_pm, ROUND(reb*1.0/gp,1) AS reb_pm, ROUND(ast*1.0/gp,1) AS ast_pm
FROM player_season_stats WHERE player LIKE '%Joki%' OR player LIKE '%Antetokounmpo%';

-- Agrégation par équipe
SELECT team_code, team_name, SUM(reb) AS rebonds, SUM(ast) AS passes
FROM player_season_stats GROUP BY team_code, team_name ORDER BY rebonds DESC LIMIT 5;

-- Filtre multicritère : vétérans efficaces et réguliers
SELECT player, team_code, age, gp, ts_pct FROM player_season_stats
WHERE age >= 30 AND ts_pct > 60 AND gp >= 50 ORDER BY ts_pct DESC;

-- Moyenne pondérée par le temps de jeu
SELECT team_code, ROUND(SUM(net_rtg*min*gp)/SUM(min*gp),1) AS net_rtg_pondere
FROM player_season_stats GROUP BY team_code ORDER BY net_rtg_pondere DESC;
```

**Domicile / extérieur, 5 derniers matchs** : impossible avec les données actuelles. Une fois `matches`
alimentée (et une table `player_game_stats(match_id, player_id, …)` ajoutée), la comparaison
domicile/extérieur s'écrirait ainsi :

```sql
SELECT CASE WHEN m.home_team = p.team_code THEN 'domicile' ELSE 'extérieur' END AS lieu,
       ROUND(AVG(g.reb), 1) AS rebonds_moyens
FROM player_game_stats g JOIN matches m USING (match_id) JOIN players p USING (player_id)
WHERE p.team_code = 'OKC' GROUP BY lieu;
```

## Sécurité du Tool SQL
- Connexion en **lecture seule** (`sqlite:///file:…?mode=ro&uri=true`) : toute écriture échoue au niveau de SQLite (testé dans `tests/test_ingestion_and_sql.py`).
- `validate_sql` : une seule instruction, qui commence par `SELECT`/`WITH`, sans mot-clé de modification. Un `LIMIT 50` est imposé.
- En PostgreSQL, l'équivalent serait un rôle dédié avec `GRANT SELECT` sur la seule vue `player_season_stats`.
