import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agents import MathAgent
from config import AppConfig
from history import HistoryError, load_history, parse_pokerstars_hand
from llm import LLMError, LMStudioClient
from math_engine import describe_draws, equity_vs_hands, next_card_impacts_vs_range, stack_to_pot_ratio
from models import ActionType, AppMode, HandState, PlayerState, parse_cards
from simulator import Table, TableConfig, build_pots
from storage import Storage
from ui import parse_action_history


def test_spr_and_draws_on_flush_draw():
    report = describe_draws(parse_cards("Ah Kh"), parse_cards("2h 7h 9c"))
    assert "флеш-дро" in report.draws
    assert report.out_count >= 9
    assert report.rule_of_4_pct is not None
    assert report.rule_of_2_pct == min(100.0, report.out_count * 2)
    assert any("приближение" in note for note in report.notes)
    assert stack_to_pot_ratio(97.5, 6.5) == 97.5 / 6.5


def test_next_cards_vs_range_are_monte_carlo():
    impacts = next_card_impacts_vs_range(
        parse_cards("Ah Kh"),
        parse_cards("2c 7d 9s"),
        range_spec="QQ+",
        iterations=40,
        seed=3,
    )
    assert impacts
    assert all(item.exact is False for item in impacts)
    assert all(item.method == "monte_carlo_range" for item in impacts)


def test_math_agent_trainer_includes_spr_and_range_note():
    hero = PlayerState(0, "Hero", 100, "BTN", parse_cards("Ah Kh"), is_hero=True, cards_visible=True)
    villain = PlayerState(1, "Villain", 97.5, "BB", [], committed_bb=2.5, street_committed_bb=2.5)
    state = HandState(
        hand_id="spr",
        players=[hero, villain],
        board=parse_cards("2c 7d 9s"),
        pot_bb=6.5,
        actor_seat=0,
        current_bet_bb=2.5,
        mode=AppMode.TRAINER,
    )
    result = MathAgent(iterations=80, seed=1).run(state, range_spec="random")
    assert result.ok
    assert result.payload["spr"] is not None
    assert abs(result.payload["spr"] - (97.5 / 6.5)) < 1e-9
    assert "Monte Carlo" in result.payload["next_card_note"]
    assert result.payload["next_cards"]
    assert result.payload["next_cards"][0]["exact"] is False


def test_session_report_uses_recorded_results_only(tmp_path):
    storage = Storage(tmp_path / "report.sqlite3")
    empty = storage.session_report()
    assert "winrate" not in empty
    assert "bb_per_100" not in empty
    storage.log_event("hand_result", {"hand_id": "a", "net_bb": 4.0, "won": True})
    storage.log_event("hand_result", {"hand_id": "b", "net_bb": -2.0, "won": False})
    storage.log_event(
        "action_compare",
        {
            "hand_id": "a",
            "actual_action": "call",
            "recommended_action": "fold",
            "actual_ev_bb": 0.4,
            "recommended_ev_bb": 0.0,
        },
    )
    report = storage.session_report()
    assert report["result_hands"] == 2
    assert report["winrate"] == 0.5
    assert abs(report["bb_per_100"] - 100.0) < 1e-9
    assert report["action_compares"] == 1
    assert report["action_match_rate"] == 0.0
    assert report["avg_actual_ev_bb"] == 0.4


def test_pokerstars_cash_parser_and_incomplete_error():
    hands = load_history("examples/pokerstars_cash_sample.txt")
    assert hands[0].hand_id == "ps-1000000001"
    assert [card.code for card in hands[0].hero().hole_cards] == ["Ah", "Kh"]
    assert hands[0].board[0].code == "2c"
    assert any(item.action == ActionType.RAISE for item in hands[0].actions)
    try:
        parse_pokerstars_hand(
            "PokerStars Hand #2:  Hold'em No Limit ($0.50/$1.00 USD)\nSeat 1: Hero ($100 in chips)\n"
        )
        assert False
    except HistoryError as exc:
        assert "неполная" in str(exc).lower() or "SUMMARY" in str(exc)


def test_pokerstars_tournament_rejected():
    text = (
        "PokerStars Hand #9: Tournament #55, $1+$0 Hold'em No Limit - 2026/12/01 12:00:00 ET\n"
        "*** SUMMARY ***\nTotal pot 10\n"
    )
    try:
        parse_pokerstars_hand(text)
        assert False
    except HistoryError as exc:
        assert "cash" in str(exc).lower() or "Hold'em" in str(exc)


def test_live_unequal_allin_side_pots():
    table = Table(TableConfig(player_count=6, seed=11, starting_stack_bb=40))
    stacks = [6.0, 12.0, 20.0, 40.0, 40.0, 40.0]
    state = table.start_hand(stacks=stacks)
    initial = sum(stacks)
    guard = 0
    while state.actor_seat is not None and state.street.value != "showdown" and guard < 40:
        legal = {item.action for item in table.legal_actions()}
        if ActionType.ALL_IN in legal:
            table.apply(ActionType.ALL_IN)
        elif ActionType.CALL in legal:
            table.apply(ActionType.CALL)
        elif ActionType.CHECK in legal:
            table.apply(ActionType.CHECK)
        else:
            table.apply(ActionType.FOLD)
        guard += 1
        state = table.state
    assert state.street.value == "showdown"
    pots = build_pots(state.players)
    assert len(pots) >= 2
    assert abs(sum(pot.amount_bb for pot in pots) - sum(player.committed_bb for player in state.players)) < 1e-6
    assert abs(sum(player.stack_bb for player in state.players) - initial) < 1e-6
    short = min(stacks)
    assert pots[0].amount_bb <= short * 6 + 1e-6
    assert 0 in pots[0].eligible_seats or state.player(0).folded
    assert any("Вскрытие" in line or "забирает банк" in line for line in table.log)


def test_parse_action_history_field():
    records = parse_action_history("0 preflop raise 2.5; 1 flop bet 2.5")
    assert records[0].action == ActionType.RAISE
    assert records[1].amount_bb == 2.5


class _SlowHandler(BaseHTTPRequestHandler):
    delay = 1.2
    status = 200

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        time.sleep(self.delay)
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "poker-local",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps({"action": "fold", "explanation": "x"})},
                    "finish_reason": "stop",
                }
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            return


def _serve(delay: float):
    handler = type("Handler", (_SlowHandler,), {"delay": delay})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_llm_timeout_on_slow_request():
    server = _serve(1.5)
    try:
        config = AppConfig(
            lm_base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
            model="poker-local",
            timeout_sec=0.3,
        )
        client = LMStudioClient(config)
        try:
            client.complete("s", "u", "slow")
            assert False, "slow request must timeout"
        except LLMError as exc:
            assert exc.kind == "timeout"
    finally:
        server.shutdown()


def test_llm_cancel_discards_late_response():
    server = _serve(0.8)
    try:
        config = AppConfig(
            lm_base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
            model="poker-local",
            timeout_sec=5,
        )
        client = LMStudioClient(config)
        errors: list[LLMError] = []

        def run():
            try:
                client.complete("s", "u", "late")
            except LLMError as exc:
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        time.sleep(0.15)
        client.cancel()
        worker.join(timeout=5)
        assert errors
        assert errors[0].kind == "cancelled"
    finally:
        server.shutdown()


def test_measured_flop_equity_spot_is_exact():
    result = equity_vs_hands(parse_cards("As Ac"), [parse_cards("Kh Qd")], parse_cards("7c 2d 8s"))
    assert result.exact
    assert result.iterations == 990
    assert result.elapsed_ms > 0
