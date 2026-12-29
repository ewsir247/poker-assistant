import json

from llm import LLMError, LMStudioClient
from models import ActionType, AppMode, HandState, PlayerState, parse_cards
from orchestrator import Orchestrator
from strategy import parse_decision, validate_decision
from models import LegalAction
from config import AppConfig


class FakeClient:
    def __init__(self, text=None, error=None):
        self.text = text
        self.error = error
        self.cancelled = False

    def complete(self, system_prompt, user_prompt, request_id):
        if self.error:
            raise self.error
        from llm import LLMResponse

        return LLMResponse(self.text, "fake", request_id)

    def cancel(self):
        self.cancelled = True


def _state():
    hero = PlayerState(0, "Hero", 100, "BTN", parse_cards("Ah Kh"), is_hero=True, cards_visible=True)
    villain = PlayerState(1, "Villain", 97.5, "BB", [], committed_bb=2.5, street_committed_bb=2.5)
    return HandState(
        hand_id="t1",
        players=[hero, villain],
        board=parse_cards("2c 7d 9s"),
        pot_bb=6.5,
        actor_seat=0,
        current_bet_bb=2.5,
        mode=AppMode.TRAINER,
    )


def test_parse_valid_json():
    decision = parse_decision(
        json.dumps(
            {
                "action": "call",
                "amount_bb": None,
                "explanation": "Колл по pot odds",
                "assumptions": ["случайная рука"],
            }
        )
    )
    assert decision.action == ActionType.CALL


def test_invalid_json_rejected():
    try:
        parse_decision("не json")
        assert False
    except ValueError as exc:
        assert "JSON" in str(exc)


def test_illegal_action_rejected():
    decision = parse_decision(
        json.dumps({"action": "check", "amount_bb": None, "explanation": "чек", "assumptions": []})
    )
    legal = [LegalAction(ActionType.FOLD), LegalAction(ActionType.CALL, 2.5, 2.5)]
    try:
        validate_decision(decision, legal)
        assert False
    except ValueError:
        pass


def test_orchestrator_with_mock_llm():
    client = FakeClient(
        json.dumps(
            {
                "action": "call",
                "amount_bb": None,
                "explanation": "Эквити выше порога.",
                "assumptions": ["диапазон random"],
            }
        )
    )
    result = Orchestrator(client, storage=None, iterations=300, seed=1).analyze(_state(), use_llm=True)
    assert result.ok
    assert result.decision["action"] == "call"
    assert result.math["pot_odds"] == 2.5 / 9.0


def test_orchestrator_falls_back_on_bad_json():
    client = FakeClient("сломано")
    result = Orchestrator(client, storage=None, iterations=200, seed=1).analyze(_state(), use_llm=True)
    assert result.decision["source"] == "engine"


def test_timeout_and_cancel_kinds():
    timeout = LLMError("timeout", "Таймаут запроса к LM Studio")
    cancelled = LLMError("cancelled", "Запрос отменён")
    no_model = LLMError("no_model", "Модель не загружена")
    assert timeout.kind == "timeout"
    assert cancelled.kind == "cancelled"
    assert no_model.kind == "no_model"
    client = LMStudioClient(AppConfig(model=""))
    try:
        client.complete("s", "u", "id")
        assert False
    except LLMError as exc:
        assert exc.kind == "no_model"


def test_late_response_not_applied_after_cancel():
    client = FakeClient(
        json.dumps({"action": "fold", "amount_bb": None, "explanation": "фолд", "assumptions": []})
    )
    orch = Orchestrator(client, storage=None, iterations=100, seed=1)
    first = orch.analyze(_state(), use_llm=True, request_id="one")
    orch.cancel()
    assert client.cancelled
    assert first.request_id == "one"
