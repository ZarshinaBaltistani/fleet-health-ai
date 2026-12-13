"""SQLite storage and the SQL queries behind the dashboard KPIs."""
import json
import sqlite3
from contextlib import contextmanager

import pandas as pd

from .config import CRITICAL_RUL, DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS engines (
    unit INTEGER PRIMARY KEY,
    last_cycle INTEGER NOT NULL,
    predicted_rul REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('healthy','warning','critical')),
    anomalies_recent INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sensor_readings (
    unit INTEGER NOT NULL REFERENCES engines(unit),
    cycle INTEGER NOT NULL,
    {sensor_cols},
    anomaly_score REAL,
    is_anomaly INTEGER,
    PRIMARY KEY (unit, cycle)
);
CREATE TABLE IF NOT EXISTS maintenance_logs (
    log_id INTEGER PRIMARY KEY,
    unit INTEGER NOT NULL REFERENCES engines(unit),
    cycle INTEGER NOT NULL,
    log_date TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS idx_readings_unit ON sensor_readings(unit);
CREATE INDEX IF NOT EXISTS idx_logs_unit ON maintenance_logs(unit);
"""


@contextmanager
def connect(path=None):
    conn = sqlite3.connect(path or DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def build(engines, readings, logs, meta: dict, sensor_cols, path=None):
    path = path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    with connect(path) as conn:
        cols = ",\n    ".join(f"{c} REAL" for c in sensor_cols)
        conn.executescript(SCHEMA.format(sensor_cols=cols))
        engines.to_sql("engines", conn, if_exists="append", index=False)
        readings.to_sql("sensor_readings", conn, if_exists="append", index=False)
        logs.to_sql("maintenance_logs", conn, if_exists="append", index=False)
        conn.executemany("INSERT INTO meta VALUES (?, ?)",
                         [(k, json.dumps(v)) for k, v in meta.items()])
        conn.commit()


def rows(conn, sql, params=()):
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def kpis(conn) -> dict:
    sql = """
    SELECT COUNT(*)                                            AS total_engines,
           ROUND(AVG(predicted_rul), 1)                        AS avg_rul,
           SUM(CASE WHEN status = 'critical' THEN 1 ELSE 0 END) AS critical,
           SUM(CASE WHEN status = 'warning'  THEN 1 ELSE 0 END) AS warning,
           SUM(CASE WHEN status = 'healthy'  THEN 1 ELSE 0 END) AS healthy,
           SUM(anomalies_recent)                               AS anomalies_recent,
           ROUND(100.0 * SUM(CASE WHEN status = 'healthy' THEN 1 ELSE 0 END)
                 / COUNT(*), 1)                                AS fleet_health_pct
    FROM engines
    """
    return dict(conn.execute(sql).fetchone())


def engines(conn, status=None):
    sql = "SELECT * FROM engines"
    params = ()
    if status:
        sql += " WHERE status = ?"
        params = (status,)
    return rows(conn, sql + " ORDER BY predicted_rul ASC", params)


def engine(conn, unit: int):
    r = conn.execute("SELECT * FROM engines WHERE unit = ?", (unit,)).fetchone()
    return dict(r) if r else None


def readings(conn, unit: int, cols):
    select = ", ".join(["cycle"] + list(cols) + ["anomaly_score", "is_anomaly"])
    return rows(conn, f"SELECT {select} FROM sensor_readings WHERE unit = ? ORDER BY cycle", (unit,))


def logs(conn, unit=None):
    if unit is None:
        return rows(conn, "SELECT * FROM maintenance_logs ORDER BY log_id")
    return rows(conn, "SELECT * FROM maintenance_logs WHERE unit = ? ORDER BY cycle", (unit,))


def rul_distribution(conn):
    sql = """
    SELECT CAST(predicted_rul / 25 AS INTEGER) * 25 AS bucket, COUNT(*) AS engines
    FROM engines GROUP BY bucket ORDER BY bucket
    """
    return rows(conn, sql)


def critical_units(conn):
    return [r["unit"] for r in rows(
        conn, "SELECT unit FROM engines WHERE predicted_rul < ? ORDER BY predicted_rul",
        (CRITICAL_RUL,))]


def meta(conn):
    return {r["key"]: json.loads(r["value"]) for r in rows(conn, "SELECT * FROM meta")}
