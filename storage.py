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
        parsed_events = []
        for event in events:
            payload = event.get("payload")
            if isinstance(payload, str):
                payload = json.loads(payload)
            parsed_events.append({"created_at": event["created_at"], "kind": event["kind"], "payload": payload})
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

        results = [
            item["payload"]
            for item in parsed_events
            if item["kind"] == "hand_result" and isinstance(item["payload"].get("net_bb"), (int, float))
        ]
        if results:
            nets = [float(item["net_bb"]) for item in results]
            wins = sum(1 for item in results if item.get("won") is True or float(item["net_bb"]) > 0)
            report["result_hands"] = len(results)
            report["net_bb"] = sum(nets)
            report["winrate"] = wins / len(results)
            report["bb_per_100"] = (sum(nets) / len(results)) * 100.0
        else:
            report["results_note"] = "Нет записанных результатов раздач, winrate и BB/100 не считаются."

        compares = [
            item["payload"]
            for item in parsed_events
            if item["kind"] == "action_compare"
            and item["payload"].get("actual_action")
            and item["payload"].get("recommended_action")
        ]
        if compares:
            matched = sum(
                1 for item in compares if item.get("actual_action") == item.get("recommended_action")
            )
            report["action_compares"] = len(compares)
            report["action_match_rate"] = matched / len(compares)
            ev_pairs = [
                item
                for item in compares
                if isinstance(item.get("actual_ev_bb"), (int, float))
                and isinstance(item.get("recommended_ev_bb"), (int, float))
            ]
            if ev_pairs:
                report["ev_compare_samples"] = len(ev_pairs)
                report["avg_actual_ev_bb"] = sum(float(item["actual_ev_bb"]) for item in ev_pairs) / len(ev_pairs)
                report["avg_recommended_ev_bb"] = sum(float(item["recommended_ev_bb"]) for item in ev_pairs) / len(
                    ev_pairs
                )
        else:
            report["compare_note"] = "Нет сохранённых пар фактическое/рекомендованное действие."
        return report


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
