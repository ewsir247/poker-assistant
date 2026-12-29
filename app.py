"""Точка входа учебного покерного ассистента."""

from __future__ import annotations

import argparse
import json
import sys

from config import AppConfig
from llm import LMStudioClient
from models import AppMode, HandState, PlayerState, parse_cards, street_from_board
from orchestrator import Orchestrator
from simulator import Table, TableConfig, heuristic_policy
from storage import Storage


def build_demo_state() -> HandState:
    hero = PlayerState(0, "Hero", 100, "BTN", parse_cards("Ah Kh"), is_hero=True, cards_visible=True)
    villain = PlayerState(1, "Villain", 97.5, "BB", [], committed_bb=2.5, street_committed_bb=2.5)
    board = parse_cards("2c 7d 9s")
    return HandState(
        hand_id="demo-ak-flop",
        players=[hero, villain],
        board=board,
        pot_bb=6.5,
        street=street_from_board(board),
        actor_seat=0,
        current_bet_bb=2.5,
        mode=AppMode.TRAINER,
    )


def run_cli_demo(use_llm: bool) -> int:
    config = AppConfig.load()
    client = LMStudioClient(config)
    storage = Storage()
    orchestrator = Orchestrator(client, storage, iterations=config.equity_iterations, seed=config.equity_seed)
    try:
        info = client.check_connection()
        print("LM Studio:", info["message"], info["models"])
    except Exception as exc:  # noqa: BLE001
        print("LM Studio недоступен:", exc)
        use_llm = False
    result = orchestrator.analyze(build_demo_state(), range_spec="random", use_llm=use_llm)
    print(json.dumps({"ok": result.ok, "math": result.math, "decision": result.decision, "trace": result.trace}, ensure_ascii=False, indent=2))
    decision = result.decision or {}
    math = result.math or {}
    equity_kind = "точная" if math.get("equity_exact") else "оценка"
    print(
        "Рекомендация движка:",
        decision.get("action"),
        f"equity {math.get('hero_equity', 0) * 100:.1f}% ({equity_kind})",
        f"порог {math.get('pot_odds', 0) * 100:.1f}%",
        f"EV колла {math.get('call_ev_bb', 0):.2f} BB",
    )
    table = Table(TableConfig(player_count=2, seed=7, open_opponent_cards=True))
    table.start_hand()
    steps = 0
    while table.state and table.state.actor_seat is not None and steps < 40:
        actor = table.state.player(table.state.actor_seat)
        if actor.is_hero:
            analysis = orchestrator.analyze(table.state, use_llm=False)
            sim_decision = analysis.decision
            action = sim_decision.get("action") or "fold"
            table.apply(action, sim_decision.get("amount_bb"))
        else:
            table.step_bot_if_needed(heuristic_policy)
        steps += 1
    print("Симулятор журнал:")
    print("\n".join(table.log))
    print("Учебный режим симулятора: карты соперников открыты, постфлоп equity считается точным перебором, если лимит бордов позволяет.")
    return 0 if result.ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Учебный покерный ассистент")
    parser.add_argument("--cli", action="store_true", help="Демо без GUI")
    parser.add_argument("--no-llm", action="store_true", help="Не вызывать локальную модель")
    args = parser.parse_args()
    if args.cli:
        return run_cli_demo(use_llm=not args.no_llm)
    from ui import run_ui

    run_ui()
    return 0


if __name__ == "__main__":
    sys.exit(main())
