CREATE TABLE IF NOT EXISTS user (id INTEGER PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS place (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, type TEXT NOT NULL DEFAULT 'unknown',
  latitude REAL, longitude REAL, visibility TEXT NOT NULL DEFAULT 'private');
-- place.type is the latest of these.
CREATE TABLE IF NOT EXISTS place_type (
  id INTEGER PRIMARY KEY, place_id INTEGER NOT NULL REFERENCES place, type TEXT NOT NULL, source TEXT NOT NULL,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS photo (
  id INTEGER PRIMARY KEY, file_hash TEXT NOT NULL UNIQUE, file_name TEXT, width INTEGER, height INTEGER,
  uploaded_by INTEGER NOT NULL REFERENCES user, uploaded_at TEXT NOT NULL, capture_session TEXT);
-- Latest row is current; earlier rows are the history. NULL means unknown.
CREATE TABLE IF NOT EXISTS photo_time (
  id INTEGER PRIMARY KEY, photo_id INTEGER NOT NULL REFERENCES photo, taken_at TEXT,
  precision TEXT NOT NULL, source TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS photo_location (
  id INTEGER PRIMARY KEY, photo_id INTEGER NOT NULL REFERENCES photo, latitude REAL, longitude REAL,
  accuracy_m REAL, place_id INTEGER REFERENCES place, source TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS copy (id INTEGER PRIMARY KEY, notes TEXT);
CREATE TABLE IF NOT EXISTS sighting (
  id INTEGER PRIMARY KEY, photo_id INTEGER NOT NULL REFERENCES photo, copy_id INTEGER NOT NULL REFERENCES copy,
  created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS work (
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, authors TEXT NOT NULL DEFAULT '', first_year INTEGER,
  external_id TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS edition (
  id INTEGER PRIMARY KEY, work_id INTEGER NOT NULL REFERENCES work, title TEXT NOT NULL, publisher TEXT,
  year TEXT, isbn TEXT, format TEXT, external_id TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS model_run (
  id INTEGER PRIMARY KEY, stage TEXT NOT NULL, method TEXT NOT NULL, model TEXT NOT NULL, model_version TEXT,
  settings TEXT NOT NULL, prompt_version TEXT, photo_id INTEGER REFERENCES photo,
  sighting_id INTEGER REFERENCES sighting, raw_output TEXT, error TEXT, duration_s REAL,
  cost REAL NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evidence (
  id INTEGER PRIMARY KEY, subject_type TEXT NOT NULL, subject_id INTEGER NOT NULL, type TEXT NOT NULL,
  value TEXT NOT NULL, polarity INTEGER NOT NULL CHECK (polarity IN (-1, 1)), raw_score REAL,
  source TEXT NOT NULL, model_run_id INTEGER REFERENCES model_run, method TEXT, suggestion_visible INTEGER,
  created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS evidence_subject ON evidence (subject_type, subject_id, type);
CREATE TABLE IF NOT EXISTS evidence_link (
  evidence_id INTEGER NOT NULL REFERENCES evidence, based_on_evidence_id INTEGER REFERENCES evidence,
  crop_hash TEXT);
CREATE TABLE IF NOT EXISTS weight_event (
  id INTEGER PRIMARY KEY, source TEXT NOT NULL, evidence_type TEXT NOT NULL, weight REAL NOT NULL,
  reason TEXT, set_by TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS belief (
  id INTEGER PRIMARY KEY, subject_type TEXT NOT NULL, subject_id INTEGER NOT NULL, question TEXT NOT NULL,
  candidates TEXT NOT NULL, basis TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS belief_subject ON belief (subject_type, subject_id, question);
CREATE TABLE IF NOT EXISTS lookup_cache (query TEXT PRIMARY KEY, response TEXT NOT NULL, created_at TEXT NOT NULL);
