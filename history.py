"""Импорт истории рук: JSON poker-assistant-v1 и базовый PokerStars cash."""

from __future__ import annotations

import json
import re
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
POKERSTARS_MARK = "PokerStars Hand #"


class HistoryError(ValueError):
    """Ошибка импорта истории."""


def load_history(path: str | Path) -> list[HandState]:
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    if POKERSTARS_MARK in text and not text.lstrip().startswith(("{", "[")):
        return parse_pokerstars_text(text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        if POKERSTARS_MARK in text:
            return parse_pokerstars_text(text)
        raise HistoryError(f"Не удалось прочитать историю: {exc}") from exc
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
        notes = item.get("notes", "")
        if item.get("hero_result_bb") is not None:
            notes = (notes + f" hero_result_bb={item['hero_result_bb']}").strip()
        state = HandState(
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
            notes=notes,
        )
        if item.get("hero_result_bb") is not None:
            state.notes = notes
        return state
    except KeyError as exc:
        raise HistoryError(f"В раздаче нет обязательного поля: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HistoryError(f"Некорректная раздача: {exc}") from exc


def parse_pokerstars_text(text: str) -> list[HandState]:
    chunks = _split_pokerstars_hands(text)
    if not chunks:
        raise HistoryError("В файле нет раздач PokerStars")
    return [parse_pokerstars_hand(chunk) for chunk in chunks]


def parse_pokerstars_hand(text: str) -> HandState:
    raw = text.strip()
    if not raw:
        raise HistoryError("Пустая раздача PokerStars")
    header = raw.splitlines()[0]
    if "Tournament #" in header or "tournament" in header.lower():
        raise HistoryError("Поддерживаются только завершённые cash-раздачи PokerStars Hold'em No Limit")
    if "Hold'em No Limit" not in header and "Holdem No Limit" not in header:
        raise HistoryError("Неподдерживаемый тип игры PokerStars: нужен Hold'em No Limit cash")
    if "*** SUMMARY ***" not in raw:
        raise HistoryError("Раздача PokerStars неполная: нет блока SUMMARY")
    if "*** HOLE CARDS ***" not in raw:
        raise HistoryError("Раздача PokerStars неполная: нет блока HOLE CARDS")
    hand_id_match = re.search(r"PokerStars Hand #(\d+)", header)
    if not hand_id_match:
        raise HistoryError("Не удалось прочитать номер раздачи PokerStars")
    blinds = re.search(
        r"\((?:\$|€|£)?([0-9]*\.?[0-9]+)/(?:\$|€|£)?([0-9]*\.?[0-9]+)",
        header,
    )
    if not blinds:
        raise HistoryError("Не удалось прочитать блайнды PokerStars")
    small_blind = float(blinds.group(1))
    big_blind = float(blinds.group(2))
    if big_blind <= 0:
        raise HistoryError("Большой блайнд PokerStars должен быть больше нуля")

    seats = _parse_seats(raw, big_blind)
    if len(seats) < 2:
        raise HistoryError("В раздаче PokerStars меньше двух игроков")
    button_match = re.search(r"Seat #(\d+) is the button", raw)
    button_seat = int(button_match.group(1)) if button_match else seats[0]["seat"]
    dealt = re.search(r"Dealt to (.+?) \[([^\]]+)\]", raw)
    if not dealt:
        raise HistoryError("Раздача PokerStars неполная: нет карт героя (Dealt to)")
    hero_name = dealt.group(1).strip()
    hero_cards = parse_cards(dealt.group(2).replace("10", "T"))
    if len(hero_cards) != 2:
        raise HistoryError("У героя в истории PokerStars должны быть две карты")
    hero_seat_info = next((item for item in seats if item["name"] == hero_name), None)
    if hero_seat_info is None:
        raise HistoryError(f"Герой {hero_name} не найден среди мест PokerStars")

    board = _parse_pokerstars_board(raw)
    actions, folded_names, committed = _parse_pokerstars_actions(raw, seats, big_blind)
    shown = _parse_shown_cards(raw)
    pot_bb = _parse_total_pot_bb(raw, big_blind)
    result_bb = _parse_hero_result_bb(raw, hero_name, committed.get(hero_name, 0.0), big_blind)

    positions = _positions_for_seats(seats, button_seat)
    players: list[PlayerState] = []
    for item in seats:
        name = item["name"]
        is_hero = name == hero_name
        cards = hero_cards if is_hero else shown.get(name, [])
        players.append(
            PlayerState(
                seat=item["seat"],
                name=name,
                stack_bb=item["stack_bb"],
                position=positions.get(item["seat"], "BTN"),
                hole_cards=cards,
                committed_bb=round(committed.get(name, 0.0), 4),
                folded=name in folded_names,
                is_hero=is_hero,
                cards_visible=bool(cards),
            )
        )
    street = Street.SHOWDOWN if "*** SUMMARY ***" in raw else street_from_board(board)
    notes = "Импорт PokerStars cash."
    if result_bb is not None:
        notes += f" hero_result_bb={result_bb:.4f}"
    return HandState(
        hand_id=f"ps-{hand_id_match.group(1)}",
        players=players,
        board=board,
        pot_bb=pot_bb,
        street=street,
        actor_seat=hero_seat_info["seat"],
        button_seat=button_seat,
        small_blind_bb=small_blind / big_blind,
        big_blind_bb=1.0,
        current_bet_bb=0.0,
        actions=actions,
        pot_includes_current_bets=True,
        mode=AppMode.REVIEW,
        notes=notes,
    )


def hero_result_from_notes(notes: str) -> float | None:
    match = re.search(r"hero_result_bb=([+-]?[0-9]*\.?[0-9]+)", notes or "")
    if not match:
        return None
    return float(match.group(1))


def _split_pokerstars_hands(text: str) -> list[str]:
    parts = re.split(r"(?=PokerStars Hand #)", text)
    return [part.strip() for part in parts if part.strip().startswith("PokerStars Hand #")]


def _parse_seats(text: str, big_blind: float) -> list[dict]:
    seats = []
    for match in re.finditer(
        r"^Seat (\d+): (.+?) \((?:\$|€|£)?([0-9]*\.?[0-9]+) in chips\)",
        text,
        re.M,
    ):
        seats.append(
            {
                "seat": int(match.group(1)),
                "name": match.group(2).strip(),
                "stack_bb": float(match.group(3)) / big_blind,
            }
        )
    return seats


def _parse_pokerstars_board(text: str) -> list:
    summary = text.split("*** SUMMARY ***", 1)[-1]
    board_match = re.search(r"Board \[([^\]]+)\]", summary) or re.search(r"Board \[([^\]]+)\]", text)
    if not board_match:
        return []
    return parse_cards(board_match.group(1).replace("10", "T"))


def _parse_pokerstars_actions(
    text: str,
    seats: list[dict],
    big_blind: float,
) -> tuple[list[ActionRecord], set[str], dict[str, float]]:
    name_to_seat = {item["name"]: item["seat"] for item in seats}
    street = Street.PREFLOP
    actions: list[ActionRecord] = []
    folded: set[str] = set()
    committed: dict[str, float] = {item["name"]: 0.0 for item in seats}
    street_committed: dict[str, float] = {item["name"]: 0.0 for item in seats}
    body = text.split("*** HOLE CARDS ***", 1)[-1]
    body = body.split("*** SUMMARY ***", 1)[0]
    for line in text.splitlines():
        if "posts small blind" in line or "posts big blind" in line or "posts the ante" in line:
            name, amount = _parse_post(line)
            if name in committed:
                paid = amount / big_blind
                committed[name] += paid
                street_committed[name] += paid
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if line.startswith("*** FLOP ***"):
            street = Street.FLOP
            street_committed = {name: 0.0 for name in street_committed}
            continue
        if line.startswith("*** TURN ***"):
            street = Street.TURN
            street_committed = {name: 0.0 for name in street_committed}
            continue
        if line.startswith("*** RIVER ***"):
            street = Street.RIVER
            street_committed = {name: 0.0 for name in street_committed}
            continue
        if line.startswith("***"):
            continue
        if ": " not in line:
            continue
        name, rest = line.split(": ", 1)
        name = name.strip()
        if name not in name_to_seat:
            continue
        seat = name_to_seat[name]
        lower = rest.lower()
        if lower.startswith("folds"):
            folded.add(name)
            actions.append(ActionRecord(seat, street, ActionType.FOLD, None))
        elif lower.startswith("checks"):
            actions.append(ActionRecord(seat, street, ActionType.CHECK, 0.0))
        elif lower.startswith("calls"):
            amount = _extract_amount(rest) / big_blind
            committed[name] += amount
            street_committed[name] += amount
            actions.append(ActionRecord(seat, street, ActionType.CALL, amount))
        elif lower.startswith("bets"):
            amount = _extract_amount(rest) / big_blind
            committed[name] += amount
            street_committed[name] += amount
            actions.append(ActionRecord(seat, street, ActionType.BET, street_committed[name]))
        elif lower.startswith("raises"):
            to_amount = _extract_raise_to(rest) / big_blind
            extra = max(0.0, to_amount - street_committed[name])
            committed[name] += extra
            street_committed[name] = to_amount
            actions.append(ActionRecord(seat, street, ActionType.RAISE, to_amount))
        elif "collected" in lower or "doesn't show" in lower or "mucks" in lower or "shows" in lower:
            continue
        elif "returned" in lower:
            returned = re.search(r"\((?:\$|€|£)?([0-9]*\.?[0-9]+)\) returned to", line)
            if returned and name in committed:
                committed[name] = max(0.0, committed[name] - float(returned.group(1)) / big_blind)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        returned = re.match(
            r"Uncalled bet \((?:\$|€|£)?([0-9]*\.?[0-9]+)\) returned to (.+)$",
            line,
        )
        if returned:
            amount = float(returned.group(1)) / big_blind
            name = returned.group(2).strip()
            if name in committed:
                committed[name] = max(0.0, committed[name] - amount)
    return actions, folded, committed


def _parse_post(line: str) -> tuple[str, float]:
    match = re.match(
        r"(.+?): posts (?:small blind|big blind|the ante) (?:\$|€|£)?([0-9]*\.?[0-9]+)",
        line.strip(),
    )
    if not match:
        return "", 0.0
    return match.group(1).strip(), float(match.group(2))


def _extract_amount(text: str) -> float:
    match = re.search(r"(?:\$|€|£)?([0-9]*\.?[0-9]+)", text)
    if not match:
        raise HistoryError(f"Не удалось прочитать сумму в действии: {text}")
    return float(match.group(1))


def _extract_raise_to(text: str) -> float:
    match = re.search(r"to (?:\$|€|£)?([0-9]*\.?[0-9]+)", text)
    if match:
        return float(match.group(1))
    return _extract_amount(text)


def _parse_shown_cards(text: str) -> dict[str, list]:
    shown: dict[str, list] = {}
    for match in re.finditer(r"^Seat \d+: (.+?) (?:\(.+?\) )?(?:showed|mucked) \[([^\]]+)\]", text, re.M):
        shown[match.group(1).strip()] = parse_cards(match.group(2).replace("10", "T"))
    for match in re.finditer(r"^(.+?): shows \[([^\]]+)\]", text, re.M):
        shown[match.group(1).strip()] = parse_cards(match.group(2).replace("10", "T"))
    return shown


def _parse_total_pot_bb(text: str, big_blind: float) -> float:
    match = re.search(r"Total pot (?:\$|€|£)?([0-9]*\.?[0-9]+)", text)
    if not match:
        raise HistoryError("Раздача PokerStars неполная: нет Total pot")
    return float(match.group(1)) / big_blind


def _parse_hero_result_bb(text: str, hero_name: str, committed_bb: float, big_blind: float) -> float | None:
    collected = 0.0
    found = False
    for match in re.finditer(
        rf"^{re.escape(hero_name)} collected (?:\$|€|£)?([0-9]*\.?[0-9]+)",
        text,
        re.M,
    ):
        collected += float(match.group(1)) / big_blind
        found = True
    summary = text.split("*** SUMMARY ***", 1)[-1]
    won = re.search(
        rf"Seat \d+: {re.escape(hero_name)} .*won \((?:\$|€|£)?([0-9]*\.?[0-9]+)\)",
        summary,
    )
    if won:
        collected = float(won.group(1)) / big_blind
        found = True
    if not found and f"{hero_name} folded" not in text and "collected" not in text:
        return None
    return round(collected - committed_bb, 4)


def _positions_for_seats(seats: list[dict], button_seat: int) -> dict[int, str]:
    ordered = sorted(seats, key=lambda item: item["seat"])
    seat_ids = [item["seat"] for item in ordered]
    if button_seat not in seat_ids:
        button_seat = seat_ids[0]
    start = seat_ids.index(button_seat)
    rotated = seat_ids[start:] + seat_ids[:start]
    count = len(rotated)
    labels_hu = ["BTN", "BB"]
    labels_6 = ["BTN", "SB", "BB", "UTG", "HJ", "CO"]
    labels = labels_hu if count == 2 else labels_6[:count]
    if count not in {2, 3, 4, 5, 6}:
        labels = [f"S{index}" for index in range(count)]
        labels[0] = "BTN"
    mapping = {}
    for index, seat in enumerate(rotated):
        mapping[seat] = labels[index] if index < len(labels) else f"S{seat}"
    return mapping
