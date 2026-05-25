-- CoverIQ Database Schema
-- Run: sqlite3 coveriq.db < db.sql
-- (Or let app.py auto-create on first run)

CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    email       TEXT    UNIQUE NOT NULL,
    password    TEXT    NOT NULL,          -- bcrypt hash
    name        TEXT    NOT NULL,
    role        TEXT    NOT NULL DEFAULT 'user',  -- 'user' | 'admin'
    created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    last_login  TEXT
);

CREATE TABLE IF NOT EXISTS assessments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER REFERENCES users(id) ON DELETE SET NULL,
    -- Raw quiz inputs
    income              INTEGER,
    employment          TEXT,
    adult_dep           INTEGER,
    child_dep           INTEGER,
    infant_dep          INTEGER,
    region              TEXT,
    channel             TEXT,
    vehicles            INTEGER,
    payment             TEXT,
    deductible          TEXT,
    riders              INTEGER,
    grace               INTEGER,
    claims              INTEGER,
    clean_years         INTEGER,
    pol_dur             INTEGER,
    cancelled           INTEGER,
    broker_type         TEXT,
    month               TEXT,
    -- Model output
    predicted_bundle    INTEGER,
    confidence          REAL,
    probabilities       TEXT,   -- JSON array of all class probabilities
    -- Meta
    created_at          TEXT    NOT NULL DEFAULT (datetime('now')),
    ip_address          TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    token       TEXT PRIMARY KEY,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at  TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Default admin account  (password: admin123  — change immediately in production)
-- Password hash generated with bcrypt rounds=12
INSERT OR IGNORE INTO users (email, password, name, role)
VALUES (
    'admin@coveriq.com',
    '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMaVObfuMeKAQMBsB.6MaEmmf2',
    'Admin',
    'admin'
);