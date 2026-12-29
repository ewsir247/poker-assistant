from pathlib import Path

from history import load_history
from math_engine import pot_odds
from storage import Storage
from models import AppMode, HandState, PlayerState, parse_cards


def test_demo_history_and_pot_odds():
    hands = load_history(Path("examples/demo_hands.json"))
    assert hands[0].hand_id == "demo-ak-flop"
    odds = pot_odds(hands[0].pot_bb, 2.5, True)
    assert abs(odds.threshold - 2.5 / 9.0) < 1e-9


def test_storage_roundtrip(tmp_path):
    storage = Storage(tmp_path / "t.sqlite3")
    hero = PlayerState(0, "Hero", 100, "BTN", parse_cards("Ah Kh"), is_hero=True, cards_visible=True)
    state = HandState("h1", [hero], board=parse_cards("2c 7d 9s"), pot_bb=5, mode=AppMode.TRAINER)
    storage.save_hand(state)
    storage.save_analysis("h1", {"hero_equity": 0.44, "decision": {"action": "call"}})
    assert storage.list_hands()[0]["hand_id"] == "h1"
    report = storage.session_report()
    assert report["analyses"] == 1
    assert report["equity_avg"] == 0.44
