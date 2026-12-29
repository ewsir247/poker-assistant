"""Учебные эксперименты с колодой только внутри локального симулятора."""

from __future__ import annotations

from math_engine import equity_vs_hands
from models import Card, full_deck, parse_cards
from simulator import Table, TableConfig


def compare_deck_orders(
    hero_cards: list[str],
    villain_cards: list[str],
    board: list[str],
    stacked_board: list[str] | None = None,
    seed: int = 42,
) -> dict:
    """Сравнивает обычный борд и учебный заданный борд. Не применяется к реальным играм."""
    hero = parse_cards(hero_cards)
    villain = parse_cards(villain_cards)
    fair_board = parse_cards(board)
    fair = equity_vs_hands(hero, [villain], fair_board, seed=seed)
    result = {
        "scope": "local-simulator-only",
        "warning": "Эксперимент меняет порядок колоды только в учебной симуляции и не переносится в реальные игры.",
        "fair": {
            "board": [card.code for card in fair_board],
            "hero_equity": fair.hero_equity,
            "method": fair.method,
        },
        "target_equity": 0.65,
        "target_reached_fair": fair.hero_equity >= 0.65,
    }
    if stacked_board:
        stacked = parse_cards(stacked_board)
        stacked_eq = equity_vs_hands(hero, [villain], stacked, seed=seed)
        result["stacked"] = {
            "board": [card.code for card in stacked],
            "hero_equity": stacked_eq.hero_equity,
            "method": stacked_eq.method,
            "delta": stacked_eq.hero_equity - fair.hero_equity,
        }
        result["target_reached_stacked"] = stacked_eq.hero_equity >= 0.65
    return result


def deal_with_forced_board(hero: list[Card], villain: list[Card], board: list[Card], seed: int = 1) -> Table:
    known = {card.code for card in hero + villain + board}
    rest = [card for card in full_deck() if card.code not in known]
    # forced deck is popped from the end: first holes, then board.
    deck = rest + list(reversed(board)) + [villain[1], hero[1], villain[0], hero[0]]
    table = Table(TableConfig(player_count=2, seed=seed, open_opponent_cards=True))
    table.set_forced_deck(deck)
    table.start_hand()
    return table
