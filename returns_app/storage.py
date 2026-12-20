"""SQLite log of every prediction request, and the usage statistics the admin dashboard reads."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,          -- ISO 8601, UTC
    status        TEXT NOT NULL,          -- 'ok' or 'invalid'
    inputs        TEXT NOT NULL,          -- JSON of what the client sent
    probability   REAL,
    label         INTEGER,
    risk          TEXT,
    latency_ms    REAL,
    model_version TEXT,
    error         TEXT,
    explanation   TEXT                    -- JSON SHAP waterfall (ok rows)
);
CREATE INDEX IF NOT EXISTS ix_predictions_created ON predictions(created_at);
CREATE TABLE IF NOT EXISTS ai_explanations (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id     INTEGER NOT NULL REFERENCES predictions(id),
    created_at        TEXT NOT NULL,
    status            TEXT NOT NULL,      -- 'ok' or 'error'
    model             TEXT,
    text              TEXT,
    latency_ms        REAL,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    error             TEXT
);
CREATE INDEX IF NOT EXISTS ix_ai_prediction ON ai_explanations(prediction_id);
"""

SEGMENTS = ("shippingCountry", "productType", "brandDesc")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            # Databases created before explanations existed lack the column: add it first.
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(predictions)")}
            if cols and "explanation" not in cols:
                self._conn.execute("ALTER TABLE predictions ADD COLUMN explanation TEXT")
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def log(self, *, status: str, inputs: dict, probability: float | None = None, label: int | None = None,
            risk: str | None = None, latency_ms: float | None = None, model_version: str | None = None,
            error: str | None = None, created_at: datetime | None = None, explanation: dict | None = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO predictions (created_at, status, inputs, probability, label, risk, latency_ms,"
                " model_version, error, explanation) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ((created_at or utcnow()).isoformat(timespec="seconds"), status, json.dumps(inputs, default=str),
                 probability, label, risk, latency_ms, model_version, error,
                 json.dumps(explanation) if explanation is not None else None),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _one(self, sql: str, params: tuple = ()) -> sqlite3.Row:
        return self._all(sql, params)[0]

    def usage(self, days: int = 30) -> dict:
        now = utcnow()
        today = now.date().isoformat()
        week_ago = (now - timedelta(days=7)).isoformat(timespec="seconds")
        totals = self._one(
            """SELECT
                 COUNT(*) FILTER (WHERE status = 'ok')                          AS ok,
                 COUNT(*) FILTER (WHERE status = 'invalid')                     AS invalid,
                 COUNT(*) FILTER (WHERE status = 'ok' AND substr(created_at, 1, 10) = ?) AS today,
                 COUNT(*) FILTER (WHERE status = 'ok' AND created_at >= ?)      AS last_7_days,
                 AVG(probability)                                               AS avg_probability,
                 AVG(label)                                                     AS share_predicted_returned,
                 AVG(latency_ms)                                                AS avg_latency_ms,
                 MIN(created_at) FILTER (WHERE status = 'ok')                   AS first_at,
                 MAX(created_at) FILTER (WHERE status = 'ok')                   AS last_at
               FROM predictions""",
            (today, week_ago),
        )
        latencies = [r[0] for r in self._all(
            "SELECT latency_ms FROM predictions WHERE status = 'ok' ORDER BY latency_ms")]
        p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else None

        start = now.date() - timedelta(days=days - 1)
        counts = {r["day"]: r for r in self._all(
            """SELECT substr(created_at, 1, 10) AS day,
                      COUNT(*) FILTER (WHERE status = 'ok') AS ok,
                      COUNT(*) FILTER (WHERE status = 'invalid') AS invalid
               FROM predictions WHERE substr(created_at, 1, 10) >= ? GROUP BY day""",
            (start.isoformat(),))}
        per_day = []
        for i in range(days):
            day = (start + timedelta(days=i)).isoformat()
            row = counts.get(day)
            per_day.append({"day": day, "ok": row["ok"] if row else 0, "invalid": row["invalid"] if row else 0})

        histogram = [0] * 10
        for (p,) in self._all("SELECT probability FROM predictions WHERE status = 'ok'"):
            histogram[min(int(p * 10), 9)] += 1

        risk = {r["risk"]: r["n"] for r in self._all(
            "SELECT risk, COUNT(*) AS n FROM predictions WHERE status = 'ok' GROUP BY risk")}

        segments = {}
        for seg in SEGMENTS:
            segments[seg] = [dict(r) for r in self._all(
                f"""SELECT json_extract(inputs, '$.{seg}') AS segment, COUNT(*) AS count,
                           AVG(probability) AS avg_probability
                    FROM predictions WHERE status = 'ok' GROUP BY segment ORDER BY count DESC""")]

        return {
            "generated_at": now.isoformat(timespec="seconds"),
            "totals": {**dict(totals), "p95_latency_ms": p95},
            "per_day": per_day,
            "probability_histogram": histogram,
            "risk_counts": {k: risk.get(k, 0) for k in ("low", "medium", "high")},
            "segments": segments,
            "recent": self.recent(25),
        }

    def recent(self, limit: int = 25) -> list[dict]:
        rows = self._all("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
        return [{**{k: r[k] for k in r.keys() if k != "explanation"}, "inputs": json.loads(r["inputs"])} for r in rows]

    def get_prediction(self, prediction_id: int) -> dict | None:
        rows = self._all("SELECT * FROM predictions WHERE id = ?", (prediction_id,))
        if not rows:
            return None
        r = dict(rows[0])
        r["inputs"] = json.loads(r["inputs"])
        r["explanation"] = json.loads(r["explanation"]) if r["explanation"] else None
        return r

    # ---- AI explanations ----------------------------------------------------------------------
    def latest_ai_explanation(self, prediction_id: int) -> dict | None:
        rows = self._all("SELECT * FROM ai_explanations WHERE prediction_id = ? AND status = 'ok' "
                         "ORDER BY id DESC LIMIT 1", (prediction_id,))
        return dict(rows[0]) if rows else None

    def log_ai_explanation(self, *, prediction_id: int, status: str, model: str | None = None,
                           text: str | None = None, latency_ms: float | None = None,
                           prompt_tokens: int | None = None, completion_tokens: int | None = None,
                           error: str | None = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO ai_explanations (prediction_id, created_at, status, model, text, latency_ms,"
                " prompt_tokens, completion_tokens, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (prediction_id, utcnow().isoformat(timespec="seconds"), status, model, text, latency_ms,
                 prompt_tokens, completion_tokens, error),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def ai_usage(self, limit: int = 15) -> dict:
        totals = self._one(
            """SELECT COUNT(*) FILTER (WHERE status = 'ok')    AS ok,
                      COUNT(*) FILTER (WHERE status = 'error') AS failed,
                      AVG(latency_ms) FILTER (WHERE status = 'ok') AS avg_latency_ms,
                      SUM(prompt_tokens)     AS prompt_tokens,
                      SUM(completion_tokens) AS completion_tokens,
                      MAX(created_at)        AS last_at
               FROM ai_explanations""")
        by_model = [dict(r) for r in self._all(
            "SELECT model, COUNT(*) AS count FROM ai_explanations WHERE status = 'ok' GROUP BY model ORDER BY count DESC")]
        recent = [dict(r) for r in self._all(
            """SELECT a.*, p.probability, p.risk, p.inputs FROM ai_explanations a
               JOIN predictions p ON p.id = a.prediction_id ORDER BY a.id DESC LIMIT ?""", (limit,))]
        for r in recent:
            r["inputs"] = json.loads(r["inputs"])
        return {"totals": dict(totals), "by_model": by_model, "recent": recent}

    def mean_shap_served(self) -> list[dict]:
        """Average SHAP effect per input over the predictions actually served."""
        sums: dict[str, list[float]] = {}
        labels: dict[str, str] = {}
        for (raw,) in self._all("SELECT explanation FROM predictions WHERE status = 'ok' AND explanation IS NOT NULL"):
            for f in json.loads(raw)["factors"]:
                sums.setdefault(f["input"], []).append(f["impact_pp"])
                labels[f["input"]] = f["label"]
        rows = [{"input": k, "label": labels[k], "mean_impact_pp": sum(v) / len(v),
                 "mean_abs_impact_pp": sum(abs(x) for x in v) / len(v), "count": len(v)} for k, v in sums.items()]
        return sorted(rows, key=lambda r: -r["mean_abs_impact_pp"])

    def all_rows(self) -> list[sqlite3.Row]:
        return self._all("SELECT * FROM predictions ORDER BY id")
