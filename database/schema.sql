-- Schéma relationnel SportSee (SQLite). Documentation détaillée : docs/database.md
PRAGMA foreign_keys = ON;

DROP VIEW IF EXISTS player_season_stats;
DROP TABLE IF EXISTS stats;
DROP TABLE IF EXISTS matches;
DROP TABLE IF EXISTS reports;
DROP TABLE IF EXISTS players;
DROP TABLE IF EXISTS teams;

CREATE TABLE teams (
    code TEXT PRIMARY KEY CHECK (length(code) = 3),
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE players (
    player_id INTEGER PRIMARY KEY,
    name      TEXT    NOT NULL,
    team_code TEXT    NOT NULL REFERENCES teams(code),
    age       INTEGER CHECK (age BETWEEN 17 AND 50),
    UNIQUE (name, team_code)
);

-- Une ligne = un joueur sur une saison. Valeurs = TOTAUX de la saison,
-- sauf `min` (minutes moyennes par match), les pourcentages et les ratings.
CREATE TABLE stats (
    player_id   INTEGER NOT NULL REFERENCES players(player_id),
    season      TEXT    NOT NULL,
    season_type TEXT    NOT NULL DEFAULT 'regular' CHECK (season_type IN ('regular', 'playoffs')),
    gp INTEGER, w INTEGER, l INTEGER, min REAL,
    pts INTEGER, fgm INTEGER, fga INTEGER, fg_pct REAL,
    three_pm INTEGER, three_pa INTEGER, three_pct REAL,
    ftm INTEGER, fta INTEGER, ft_pct REAL,
    oreb INTEGER, dreb INTEGER, reb INTEGER,
    ast INTEGER, tov INTEGER, stl INTEGER, blk INTEGER, pf INTEGER,
    fp REAL, dd2 INTEGER, td3 INTEGER, plus_minus REAL,
    off_rtg REAL, def_rtg REAL, net_rtg REAL,
    ast_pct REAL, ast_to REAL, ast_ratio REAL,
    oreb_pct REAL, dreb_pct REAL, reb_pct REAL, to_ratio REAL,
    efg_pct REAL, ts_pct REAL, usg_pct REAL, pace REAL, pie REAL, poss INTEGER,
    PRIMARY KEY (player_id, season, season_type),
    CHECK (w + l = gp),
    CHECK (fgm <= fga AND three_pm <= three_pa AND ftm <= fta)
);

-- Prête pour un flux match par match (scores, domicile/extérieur).
-- VIDE avec les données actuelles : l'Excel fourni ne contient que des agrégats saison.
CREATE TABLE matches (
    match_id   INTEGER PRIMARY KEY,
    season     TEXT NOT NULL,
    game_date  DATE NOT NULL,
    home_team  TEXT NOT NULL REFERENCES teams(code),
    away_team  TEXT NOT NULL REFERENCES teams(code),
    home_score INTEGER,
    away_score INTEGER,
    CHECK (home_team <> away_team)
);

-- Rapports textuels (fils Reddit OCRisés), avec métadonnées extraites par l'agent d'enrichissement.
CREATE TABLE reports (
    report_id         INTEGER PRIMARY KEY,
    source_file       TEXT NOT NULL UNIQUE,
    title             TEXT,
    posted_on         TEXT,
    topic             TEXT,
    teams_mentioned   TEXT,  -- liste JSON de codes équipe
    players_mentioned TEXT,  -- liste JSON de noms
    content           TEXT NOT NULL
);

CREATE INDEX idx_players_team ON players(team_code);
CREATE INDEX idx_matches_teams ON matches(home_team, away_team);

-- Vue dénormalisée : c'est la table que le Tool SQL interroge en priorité (pas de jointure à générer).
CREATE VIEW player_season_stats AS
SELECT p.name AS player, p.team_code, t.name AS team_name, p.age, s.*
FROM stats s
JOIN players p ON p.player_id = s.player_id
JOIN teams t   ON t.code = p.team_code;
