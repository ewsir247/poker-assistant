"""SQLite: сохранение рук и результатов анализа."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from config import DB_PATH, ensure_data_dir
from models import HandState


class Storage:
    def __init__(self, path: Path | None = None) -> None:
        ensure_data_dir()
        self.path = path or DB_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS hands (
                    hand_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hand_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                """
            )

    def save_hand(self, state: HandState) -> None:
        payload = json.dumps(state.public_view(), ensure_ascii=False)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO hands(hand_id, created_at, mode, payload)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(hand_id) DO UPDATE SET payload=excluded.payload, mode=excluded.mode
                """,
                (state.hand_id, _now(), state.mode.value, payload),
            )

    def save_analysis(self, hand_id: str, payload: dict) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO analyses(hand_id, created_at, payload) VALUES (?, ?, ?)",
                (hand_id, _now(), json.dumps(payload, ensure_ascii=False)),
            )

    def list_hands(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT hand_id, created_at, mode, payload FROM hands ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def list_analyses(self, hand_id: str | None = None) -> list[dict]:
        query = "SELECT id, hand_id, created_at, payload FROM analyses"
        params: tuple = ()
        if hand_id:
            query += " WHERE hand_id = ?"
            params = (hand_id,)
        query += " ORDER BY id DESC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item["payload"])
            result.append(item)
        return result

    def log_event(self, kind: str, payload: dict) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO session_events(created_at, kind, payload) VALUES (?, ?, ?)",
                (_now(), kind, json.dumps(payload, ensure_ascii=False)),
            )

    def session_report(self) -> dict:
        analyses = self.list_analyses()
        events = []
        with self._connect() as connection:
            events = [
                dict(row)
                for row in connection.execute(
                    "SELECT created_at, kind, payload FROM session_events ORDER BY id"
                ).fetchall()
            ]
        equities = []
        for item in analyses:
            equity = item["payload"].get("hero_equity")
            if isinstance(equity, (int, float)):
                equities.append(float(equity))
        report = {
            "hands": len(self.list_hands()),
            "analyses": len(analyses),
            "events": len(events),
            "equity_samples": len(equities),
        }
        if equities:
            report["equity_avg"] = sum(equities) / len(equities)
            report["equity_ge_65"] = sum(1 for value in equities if value >= 0.65) / len(equities)
        else:
            report["note"] = "Недостаточно записанных разборов для статистики."
        return report


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
