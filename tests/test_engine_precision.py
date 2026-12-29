import json

from agents import CriticAgent, MathAgent
from engine import EQUITY_CALL_MARGIN, engine_decision
from history import load_history
from models import ActionType, AppMode, HandState, PlayerState, parse_cards
from orchestrator import Orchestrator
from simulator import Table, TableConfig
from strategy import legal_actions_for_state
from ui import format_analysis


class FakeClient:
    def __init__(self, text=None, error=None):
        self.text = text
        self.error = error

    def complete(self, system_prompt, user_prompt, request_id):
        if self.error:
            raise self.error
        from llm import LLMResponse

        return LLMResponse(self.text, "fake", request_id)

    def cancel(self):
        return None


def _trainer_state(hero_cards="Ah Kh", board="2c 7d 9s", pot=6.5, to_call=2.5, stack=100.0):
    hero = PlayerState(0, "Hero", stack, "BTN", parse_cards(hero_cards), is_hero=True, cards_visible=True)
    villain = PlayerState(1, "Villain", 97.5, "BB", [], committed_bb=to_call, street_committed_bb=to_call)
    return HandState(
        hand_id="engine-demo",
        players=[hero, villain],
        board=parse_cards(board) if board else [],
        pot_bb=pot,
        actor_seat=0,
        current_bet_bb=to_call,
        mode=AppMode.TRAINER,
    )


def _math_for(state, iterations=400, seed=1):
    result = MathAgent(iterations=iterations, seed=seed).run(state, range_spec="random")
    assert result.ok
    return result.payload


def test_engine_calls_when_equity_covers_pot_odds():
    state = _trainer_state()
    math = _math_for(state)
    decision = engine_decision(state, math, legal_actions_for_state(state))
    assert math["hero_equity"] >= math["pot_odds"]
    assert decision.action == ActionType.CALL
    assert decision.source == "engine"
    assert "не GTO" in decision.explanation
    assert "порог колла" in decision.explanation
    assert "EV колла" in decision.explanation
    assert f"{math['hero_equity'] * 100:.1f}%" in decision.explanation


def test_engine_folds_when_equity_below_pot_odds():
    state = _trainer_state(hero_cards="3c 4d")
    math = _math_for(state, iterations=800, seed=2)
    decision = engine_decision(state, math, legal_actions_for_state(state))
    assert math["hero_equity"] < math["pot_odds"]
    assert decision.action == ActionType.FOLD
    assert decision.action in {item.action for item in legal_actions_for_state(state)}


def test_engine_checks_when_check_is_free_and_equity_is_not_value():
    hero = PlayerState(0, "Hero", 100, "BTN", parse_cards("3c 4d"), is_hero=True, cards_visible=True)
    villain = PlayerState(1, "Villain", 100, "BB", [])
    state = HandState(
        hand_id="free-check",
        players=[hero, villain],
        board=parse_cards("2c 7d 9s"),
        pot_bb=6.5,
        actor_seat=0,
        current_bet_bb=0.0,
        mode=AppMode.TRAINER,
    )
    math = _math_for(state, iterations=500, seed=3)
    decision = engine_decision(state, math, legal_actions_for_state(state))
    assert math["to_call_bb"] == 0
    assert decision.action == ActionType.CHECK


def test_engine_bet_size_stays_inside_legal_range():
    hero = PlayerState(0, "Hero", 100, "BTN", parse_cards("Ah Ad"), is_hero=True, cards_visible=True)
    villain = PlayerState(1, "Villain", 100, "BB", [])
    state = HandState(
        hand_id="value-bet",
        players=[hero, villain],
        board=parse_cards("As 7d 2c"),
        pot_bb=6.0,
        actor_seat=0,
        current_bet_bb=0.0,
        mode=AppMode.TRAINER,
    )
    math = {
        "hero_equity": 0.88,
        "pot_odds": 0.0,
        "to_call_bb": 0.0,
        "call_ev_bb": 0.0,
        "pot_bb": 6.0,
        "equity_exact": False,
        "equity_notes": ["Оценка Monte Carlo, не точное значение."],
    }
    legal = legal_actions_for_state(state)
    decision = engine_decision(state, math, legal)
    assert decision.action == ActionType.BET
    spec = next(item for item in legal if item.action == ActionType.BET)
    assert spec.min_amount_bb <= decision.amount_bb <= spec.max_amount_bb


def test_llm_disagreement_keeps_engine_action():
    client = FakeClient(
        json.dumps(
            {
                "action": "fold",
                "amount_bb": None,
                "explanation": "Слабая рука, лучше фолд.",
                "assumptions": [],
            }
        )
    )
    result = Orchestrator(client, storage=None, iterations=400, seed=1).analyze(_trainer_state(), use_llm=True)
    assert result.ok
    assert result.decision["action"] == "call"
    assert result.decision["source"] == "engine"
    assert "Объяснение модели заменено" in result.decision["explanation"]
    assert result.math["equity_exact"] is False
    assert result.math["equity_label"] == "оценка"


def test_llm_down_still_returns_engine_action():
    result = Orchestrator(None, storage=None, iterations=300, seed=1).analyze(_trainer_state(), use_llm=False)
    assert result.ok
    assert result.decision["action"] == "call"
    assert result.decision["source"] == "engine"
    assert "Решение движка" in result.decision["explanation"]


def test_critic_replaces_call_below_pot_odds_margin():
    state = _trainer_state(hero_cards="3c 4d")
    math = {
        "hero_equity": 0.10,
        "pot_odds": 2.5 / 9.0,
        "to_call_bb": 2.5,
        "call_ev_bb": -1.6,
        "pot_bb": 6.5,
        "equity_exact": False,
    }
    assert math["hero_equity"] < math["pot_odds"] - EQUITY_CALL_MARGIN
    critic = CriticAgent().run(
        state,
        {
            "decision": {
                "action": "call",
                "amount_bb": None,
                "explanation": "колл",
                "assumptions": [],
                "source": "llm",
            }
        },
        math,
    )
    assert critic.ok
    assert critic.payload["replaced"] is True
    assert critic.payload["decision"]["action"] == "fold"
    assert "ниже порога" in critic.payload["reason"]


def test_critic_replaces_fold_when_check_is_free():
    hero = PlayerState(0, "Hero", 100, "BTN", parse_cards("Ah Kh"), is_hero=True, cards_visible=True)
    villain = PlayerState(1, "Villain", 100, "BB", [])
    state = HandState(
        hand_id="critic-check",
        players=[hero, villain],
        board=parse_cards("2c 7d 9s"),
        pot_bb=5.0,
        actor_seat=0,
        current_bet_bb=0.0,
        mode=AppMode.TRAINER,
    )
    math = {
        "hero_equity": 0.45,
        "pot_odds": 0.0,
        "to_call_bb": 0.0,
        "call_ev_bb": 0.0,
        "pot_bb": 5.0,
        "equity_exact": False,
    }
    critic = CriticAgent().run(
        state,
        {
            "decision": {
                "action": "fold",
                "amount_bb": None,
                "explanation": "фолд",
                "assumptions": [],
                "source": "llm",
            }
        },
        math,
    )
    assert critic.payload["replaced"] is True
    assert critic.payload["decision"]["action"] == "check"
    assert "бесплатном чеке" in critic.payload["reason"]


def test_critic_replaces_illegal_action():
    state = _trainer_state()
    math = _math_for(state, iterations=200, seed=1)
    critic = CriticAgent().run(
        state,
        {
            "decision": {
                "action": "check",
                "amount_bb": None,
                "explanation": "чек",
                "assumptions": [],
                "source": "llm",
            }
        },
        math,
    )
    assert critic.payload["replaced"] is True
    assert critic.payload["decision"]["action"] in {item.action.value for item in legal_actions_for_state(state)}


def _sim_flop_state(open_cards: bool):
    table = Table(TableConfig(player_count=2, seed=7, open_opponent_cards=open_cards))
    table.start_hand()
    table.apply(ActionType.CALL)
    table.apply(ActionType.CHECK)
    assert table.state.street.value == "flop"
    return table.state


def test_simulator_study_mode_uses_exact_equity():
    state = _sim_flop_state(True)
    result = MathAgent(iterations=80, seed=1).run(state)
    assert result.ok
    assert result.payload["study_mode"] is True
    assert result.payload["equity_exact"] is True
    assert result.payload["equity_label"] == "точная"
    assert result.payload["equity_method"] == "exact"


def test_simulator_hidden_cards_stay_estimate():
    state = _sim_flop_state(False)
    result = MathAgent(iterations=80, seed=1).run(state)
    assert result.ok
    assert result.payload["study_mode"] is False
    assert result.payload["equity_exact"] is False
    assert result.payload["equity_label"] == "оценка"
    assert "Monte Carlo" in result.payload["next_card_note"]


def test_trainer_estimate_labeling():
    state = _trainer_state()
    result = Orchestrator(None, storage=None, iterations=200, seed=1).analyze(state, use_llm=False)
    assert result.math["equity_exact"] is False
    assert result.math["equity_label"] == "оценка"
    assert any("не точное значение" in note for note in result.math["equity_notes"])
    math_text, decision_text = format_analysis(result)
    assert "оценка equity, не точное значение" in math_text
    assert "Рекомендуемое действие:" in decision_text
    assert "оценка" in decision_text


def test_imported_history_never_uses_simulator_exact_mode():
    hands = load_history("examples/demo_hands.json")
    split = hands[1]
    assert split.mode == AppMode.REVIEW
    assert any(player.cards_visible and not player.is_hero for player in split.players)
    result = MathAgent(iterations=80, seed=1).run(split)
    assert result.ok
    assert result.payload["study_mode"] is False
    assert result.payload["equity_exact"] is False
    assert result.payload["equity_label"] == "оценка"


def test_imported_showdown_hand_has_no_forced_action():
    hands = load_history("examples/pokerstars_cash_sample.txt")
    result = Orchestrator(None, storage=None, iterations=80, seed=1).analyze(hands[0], use_llm=False)
    assert result.math["hero_equity"] is not None
    assert result.decision["action"] is None
    assert result.math["equity_exact"] is False
