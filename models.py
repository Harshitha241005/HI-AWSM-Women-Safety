"""
models.py - database schema and data-access functions (SQLite).

Tables follow the project specification: Users, Datasets, Models, SafetyAssessments, AssessmentPredictions
(+ PoliceStations for the verified station dataset).  All queries are parameterised (no string formatting of
user input) and foreign keys are enforced.
"""
import json
import sqlite3
from datetime import datetime

from flask import current_app, g

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    filename TEXT NOT NULL,
    dataset_type TEXT NOT NULL,          -- synthetic_demo | ncrb_real | custom
    sample_count INTEGER NOT NULL DEFAULT 0,
    upload_date TEXT NOT NULL,
    uploaded_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'uploaded',   -- uploaded | processed
    report_json TEXT                            -- preprocessing / validation report
);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    validation_metrics TEXT NOT NULL,           -- JSON
    test_metrics TEXT,                          -- JSON
    model_path TEXT NOT NULL,
    trained_at TEXT NOT NULL,
    dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    is_current INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS safety_assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    location TEXT NOT NULL,
    district TEXT NOT NULL,
    state TEXT,
    latitude REAL,
    longitude REAL,
    assessment_date TEXT NOT NULL,
    assessment_time TEXT NOT NULL,
    travel_context TEXT,
    geospatial_risk REAL NOT NULL,
    temporal_risk REAL NOT NULL,
    threat_score REAL NOT NULL,
    threat_level TEXT NOT NULL,
    priority_level TEXT NOT NULL,
    decision_fusion_output TEXT NOT NULL,       -- JSON
    recommendations TEXT NOT NULL,              -- JSON list
    explanation TEXT,                           -- JSON
    police_stations TEXT,                       -- JSON snapshot of nearest stations at assessment time
    dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assess_user ON safety_assessments(user_id, created_at);
CREATE TABLE IF NOT EXISTS assessment_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL REFERENCES safety_assessments(id) ON DELETE CASCADE,
    svm_prediction REAL, random_forest_prediction REAL, xgboost_prediction REAL,
    ann_prediction REAL, lstm_prediction REAL, final_prediction REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS police_stations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    district TEXT,
    address TEXT,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    phone TEXT,
    source TEXT NOT NULL,                       -- e.g. 'CSV upload: file.csv' or 'OpenStreetMap (community data)'
    added_at TEXT NOT NULL
);
"""


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def connect(path=None):
    path = path or current_app.config["DATABASE"]
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def get_db():
    if "db" not in g:
        g.db = connect()
    return g.db


def close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def rows(cur):
    return [dict(r) for r in cur.fetchall()]


# ------------------------------------------------------------------ users
def create_user(db, full_name, username, email, password_hash):
    cur = db.execute("INSERT INTO users(full_name, username, email, password_hash, created_at) VALUES (?,?,?,?,?)",
                     (full_name, username, email, password_hash, now()))
    db.commit()
    return cur.lastrowid


def get_user(db, user_id):
    r = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(r) if r else None


def find_user(db, identifier):
    r = db.execute("SELECT * FROM users WHERE username = ? OR email = ?", (identifier, identifier)).fetchone()
    return dict(r) if r else None


def user_exists(db, username, email):
    return db.execute("SELECT username, email FROM users WHERE username = ? OR email = ?", (username, email)).fetchall()


def update_user(db, user_id, **fields):
    allowed = {"full_name", "email", "password_hash"}
    sets = [(k, v) for k, v in fields.items() if k in allowed]
    if not sets:
        return
    db.execute("UPDATE users SET " + ", ".join(f"{k} = ?" for k, _ in sets) + " WHERE id = ?", [v for _, v in sets] + [user_id])
    db.commit()


# ------------------------------------------------------------------ datasets
def add_dataset(db, name, filename, dtype, sample_count, uploaded_by=None, report=None, status="uploaded"):
    cur = db.execute("INSERT INTO datasets(dataset_name, filename, dataset_type, sample_count, upload_date, uploaded_by, status, report_json) VALUES (?,?,?,?,?,?,?,?)",
                     (name, filename, dtype, sample_count, now(), uploaded_by, status, json.dumps(report) if report is not None else None))
    db.commit()
    return cur.lastrowid


def list_datasets(db):
    return rows(db.execute("SELECT d.*, u.username AS uploader FROM datasets d LEFT JOIN users u ON u.id = d.uploaded_by ORDER BY d.id DESC"))


def get_dataset(db, dataset_id):
    r = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    return dict(r) if r else None


def get_active_dataset(db):
    r = db.execute("SELECT * FROM datasets WHERE is_active = 1 ORDER BY id DESC LIMIT 1").fetchone()
    return dict(r) if r else None


def set_active_dataset(db, dataset_id):
    db.execute("UPDATE datasets SET is_active = 0")
    db.execute("UPDATE datasets SET is_active = 1 WHERE id = ?", (dataset_id,))
    db.commit()


def update_dataset(db, dataset_id, **fields):
    allowed = {"sample_count", "status", "report_json", "dataset_type"}
    sets = [(k, v) for k, v in fields.items() if k in allowed]
    for i, (k, v) in enumerate(sets):
        if k == "report_json" and not isinstance(v, str):
            sets[i] = (k, json.dumps(v))
    if sets:
        db.execute("UPDATE datasets SET " + ", ".join(f"{k} = ?" for k, _ in sets) + " WHERE id = ?", [v for _, v in sets] + [dataset_id])
        db.commit()


# ------------------------------------------------------------------ models
def replace_current_models(db, entries):
    db.execute("UPDATE models SET is_current = 0")
    for e in entries:
        db.execute("INSERT INTO models(model_name, model_version, validation_metrics, test_metrics, model_path, trained_at, dataset_id, is_current) VALUES (?,?,?,?,?,?,?,1)",
                   (e["model_name"], e["model_version"], json.dumps(e["validation_metrics"]), json.dumps(e.get("test_metrics")),
                    e["model_path"], now(), e.get("dataset_id")))
    db.commit()


def current_models(db):
    out = []
    for r in rows(db.execute("SELECT * FROM models WHERE is_current = 1 ORDER BY id")):
        r["validation_metrics"] = json.loads(r["validation_metrics"])
        r["test_metrics"] = json.loads(r["test_metrics"]) if r["test_metrics"] else None
        out.append(r)
    return out


# ------------------------------------------------------------------ assessments
def save_assessment(db, user_id, rec, predictions):
    ds = rec.get("dataset_id")
    if ds is not None and db.execute("SELECT 1 FROM datasets WHERE id = ?", (ds,)).fetchone() is None:
        rec = dict(rec, dataset_id=None)            # the dataset record was deleted: keep the assessment, drop the link
    cur = db.execute(
        """INSERT INTO safety_assessments(user_id, location, district, state, latitude, longitude, assessment_date, assessment_time, travel_context,
           geospatial_risk, temporal_risk, threat_score, threat_level, priority_level, decision_fusion_output, recommendations, explanation,
           police_stations, dataset_id, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (user_id, rec["location"], rec["district"], rec.get("state"), rec.get("latitude"), rec.get("longitude"), rec["assessment_date"],
         rec["assessment_time"], rec.get("travel_context"), rec["geospatial_risk"], rec["temporal_risk"], rec["threat_score"], rec["threat_level"],
         rec["priority_level"], json.dumps(rec["decision_fusion_output"]), json.dumps(rec["recommendations"]), json.dumps(rec.get("explanation")),
         json.dumps(rec.get("police_stations")), rec.get("dataset_id"), now()))
    aid = cur.lastrowid
    db.execute("""INSERT INTO assessment_predictions(assessment_id, svm_prediction, random_forest_prediction, xgboost_prediction, ann_prediction, lstm_prediction, final_prediction)
                  VALUES (?,?,?,?,?,?,?)""", (aid, predictions.get("SVM"), predictions.get("Random Forest"), predictions.get("XGBoost"),
                                              predictions.get("ANN"), predictions.get("LSTM"), rec["threat_score"]))
    db.commit()
    return aid


def _decode(r):
    for k in ("decision_fusion_output", "recommendations", "explanation", "police_stations"):
        if r.get(k):
            try:
                r[k] = json.loads(r[k])
            except (TypeError, ValueError):
                pass
    return r


def get_assessment(db, assessment_id, user_id):
    """Returns the assessment only if it belongs to user_id (per-user privacy)."""
    r = db.execute("""SELECT a.*, p.svm_prediction, p.random_forest_prediction, p.xgboost_prediction, p.ann_prediction, p.lstm_prediction, p.final_prediction
                      FROM safety_assessments a LEFT JOIN assessment_predictions p ON p.assessment_id = a.id
                      WHERE a.id = ? AND a.user_id = ?""", (assessment_id, user_id)).fetchone()
    return _decode(dict(r)) if r else None


def query_assessments(db, user_id, q=None, date_from=None, date_to=None, location=None, level=None, priority=None, limit=500, offset=0):
    sql = "SELECT * FROM safety_assessments WHERE user_id = ?"
    args = [user_id]
    if q:
        sql += " AND (location LIKE ? OR district LIKE ? OR CAST(id AS TEXT) = ?)"
        args += [f"%{q}%", f"%{q}%", q.strip()]
    if date_from:
        sql += " AND assessment_date >= ?"; args.append(date_from)
    if date_to:
        sql += " AND assessment_date <= ?"; args.append(date_to)
    if location:
        sql += " AND (location LIKE ? OR district LIKE ?)"; args += [f"%{location}%", f"%{location}%"]
    if level:
        sql += " AND threat_level = ?"; args.append(level)
    if priority:
        sql += " AND priority_level LIKE ?"; args.append(priority + "%")
    sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
    args += [limit, offset]
    return [_decode(r) for r in rows(db.execute(sql, args))]


def assessment_stats(db, user_id):
    r = db.execute("""SELECT COUNT(*) AS total,
        SUM(CASE WHEN threat_level='LOW' THEN 1 ELSE 0 END) AS low,
        SUM(CASE WHEN threat_level='MEDIUM' THEN 1 ELSE 0 END) AS medium,
        SUM(CASE WHEN threat_level='HIGH' THEN 1 ELSE 0 END) AS high,
        SUM(CASE WHEN priority_level LIKE 'P1%' THEN 1 ELSE 0 END) AS p1,
        AVG(threat_score) AS avg_score FROM safety_assessments WHERE user_id = ?""", (user_id,)).fetchone()
    d = dict(r)
    for k in ("low", "medium", "high", "p1"):
        d[k] = d[k] or 0
    d["avg_score"] = round(d["avg_score"], 3) if d["avg_score"] is not None else None
    return d


def priority_counts(db, user_id):
    return {r["priority_level"]: r["n"] for r in db.execute("SELECT priority_level, COUNT(*) AS n FROM safety_assessments WHERE user_id = ? GROUP BY priority_level", (user_id,))}


# ------------------------------------------------------------------ police stations
def station_count(db):
    return db.execute("SELECT COUNT(*) FROM police_stations").fetchone()[0]


def add_stations(db, stations, source):
    n = 0
    for s in stations:
        db.execute("INSERT INTO police_stations(name, district, address, latitude, longitude, phone, source, added_at) VALUES (?,?,?,?,?,?,?,?)",
                   (s["name"], s.get("district"), s.get("address"), float(s["latitude"]), float(s["longitude"]), s.get("phone"), source, now()))
        n += 1
    db.commit()
    return n


def all_stations(db):
    return rows(db.execute("SELECT * FROM police_stations"))


def clear_stations(db, source_prefix=None):
    if source_prefix:
        db.execute("DELETE FROM police_stations WHERE source LIKE ?", (source_prefix + "%",))
    else:
        db.execute("DELETE FROM police_stations")
    db.commit()
