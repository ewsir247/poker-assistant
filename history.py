"""Импорт истории рук. Поддерживается документированный JSON-формат poker-assistant-v1."""

from __future__ import annotations

import json
from pathlib import Path

from models import (
    ActionRecord,
    ActionType,
    AppMode,
    HandState,
    PlayerState,
    Street,
    parse_cards,
    street_from_board,
)

FORMAT_NAME = "poker-assistant-v1"


class HistoryError(ValueError):
    """Ошибка импорта истории."""


def load_history(path: str | Path) -> list[HandState]:
    target = Path(path)
    payload = json.loads(target.read_text(encoding="utf-8"))
    return parse_history_payload(payload)


def parse_history_payload(payload: dict | list) -> list[HandState]:
    if isinstance(payload, list):
        hands = payload
        fmt = FORMAT_NAME
    else:
        fmt = payload.get("format", FORMAT_NAME)
        hands = payload.get("hands", [])
    if fmt != FORMAT_NAME:
        raise HistoryError(f"Поддерживается только формат {FORMAT_NAME}")
    if not isinstance(hands, list) or not hands:
        raise HistoryError("В файле нет раздач")
    return [parse_hand(item) for item in hands]


def parse_hand(item: dict) -> HandState:
    try:
        board = parse_cards(item.get("board", []))
        hero_cards = parse_cards(item["hero"]["cards"])
        players = [
            PlayerState(
                seat=int(item["hero"].get("seat", 0)),
                name=item["hero"].get("name", "Hero"),
                stack_bb=float(item["hero"].get("stack_bb", 100)),
                position=item["hero"].get("position", "BTN"),
                hole_cards=hero_cards,
                committed_bb=float(item["hero"].get("committed_bb", 0)),
                is_hero=True,
                cards_visible=True,
            )
        ]
        for opponent in item.get("opponents", []):
            cards = parse_cards(opponent["cards"]) if opponent.get("cards") else []
            players.append(
                PlayerState(
                    seat=int(opponent.get("seat", len(players))),
                    name=opponent.get("name", f"Villain {len(players)}"),
                    stack_bb=float(opponent.get("stack_bb", 100)),
                    position=opponent.get("position", "BB"),
                    hole_cards=cards,
                    committed_bb=float(opponent.get("committed_bb", 0)),
                    folded=bool(opponent.get("folded", False)),
                    cards_visible=bool(cards),
                )
            )
        actions = []
        for raw in item.get("actions", []):
            actions.append(
                ActionRecord(
                    seat=int(raw["seat"]),
                    street=Street(raw.get("street", "preflop")),
                    action=ActionType(raw["action"]),
                    amount_bb=raw.get("amount_bb"),
                )
            )
        street = Street(item["street"]) if item.get("street") else street_from_board(board)
        return HandState(
            hand_id=str(item.get("hand_id", "imported")),
            players=players,
            board=board,
            pot_bb=float(item.get("pot_bb", 0)),
            street=street,
            actor_seat=item.get("actor_seat", players[0].seat),
            current_bet_bb=float(item.get("current_bet_bb", 0)),
            actions=actions,
            pot_includes_current_bets=bool(item.get("pot_includes_current_bets", True)),
            mode=AppMode.REVIEW,
            notes=item.get("notes", ""),
        )
    except KeyError as exc:
        raise HistoryError(f"В раздаче нет обязательного поля: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HistoryError(f"Некорректная раздача: {exc}") from exc
