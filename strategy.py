"""Формирование запроса, разбор JSON и проверка допустимости действия."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from models import ActionType, HandState, LegalAction
from simulator import Table, heuristic_policy

SYSTEM_PROMPT = """Ты помощник учебного разбора No-Limit Texas Hold'em.
Считай только по переданному состоянию и числам движка.
Не выдумывай скрытые карты соперников.
Не обещай прибыль и не называй совет GTO или солвером.
Ответь строго JSON-объектом:
{"action":"fold|check|call|bet|raise|all-in","amount_bb":null,"explanation":"...","assumptions":["..."]}
Для fold/check/call/all-in поле amount_bb должно быть null.
Для bet/raise amount_bb — итоговая сумма ставки игрока на текущей улице в BB.
Объяснение пиши по-русски, коротко.
"""


@dataclass
class StrategyDecision:
    action: ActionType
    amount_bb: float | None
    explanation: str
    assumptions: list[str]
    source: str
    raw: str = ""


def build_user_prompt(state: HandState, math_payload: dict, legal: list[LegalAction]) -> str:
    payload = {
        "state": state.public_view(),
        "engine": math_payload,
        "legal_actions": [
            {
                "action": item.action.value,
                "min_amount_bb": item.min_amount_bb,
                "max_amount_bb": item.max_amount_bb,
            }
            for item in legal
        ],
        "amount_bb_semantics": "для bet/raise итоговая ставка игрока на текущей улице",
    }
    return json.dumps(payload, ensure_ascii=False)


def parse_decision(text: str) -> StrategyDecision:
    data = _extract_json(text)
    try:
        action = ActionType(str(data["action"]).strip().lower())
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Некорректное действие модели: {data.get('action')}") from exc
    amount = data.get("amount_bb")
    if amount is not None:
        amount = float(amount)
    explanation = str(data.get("explanation") or "").strip()
    assumptions = data.get("assumptions") or []
    if not isinstance(assumptions, list):
        assumptions = [str(assumptions)]
    if not explanation:
        raise ValueError("Модель не вернула explanation")
    return StrategyDecision(
        action=action,
        amount_bb=amount,
        explanation=explanation,
        assumptions=[str(item) for item in assumptions],
        source="llm",
        raw=text,
    )


def validate_decision(decision: StrategyDecision, legal: list[LegalAction]) -> StrategyDecision:
    allowed = {item.action: item for item in legal}
    if decision.action not in allowed:
        raise ValueError(f"Модель выбрала недоступное действие: {decision.action.value}")
    spec = allowed[decision.action]
    if decision.action in {ActionType.FOLD, ActionType.CHECK, ActionType.CALL, ActionType.ALL_IN}:
        decision.amount_bb = None
        return decision
    if decision.amount_bb is None:
        raise ValueError("Для bet/raise модель должна указать amount_bb")
    if spec.min_amount_bb is not None and decision.amount_bb + 1e-9 < spec.min_amount_bb:
        raise ValueError("Размер ставки меньше минимума")
    if spec.max_amount_bb is not None and decision.amount_bb - 1e-9 > spec.max_amount_bb:
        raise ValueError("Размер ставки больше максимума")
    return decision


def fallback_decision(state: HandState, legal: list[LegalAction], math_payload: dict) -> StrategyDecision:
    hero = state.hero()
    action, amount = heuristic_policy(state, hero, legal)
    equity = math_payload.get("hero_equity")
    pot_odds = math_payload.get("pot_odds")
    explanation = "Эвристика движка без модели: решение по силе руки, pot odds и доступным действиям."
    if equity is not None and pot_odds is not None:
        explanation = (
            f"Эвристика движка: equity {equity * 100:.1f}%, порог колла {pot_odds * 100:.1f}%. "
            "Это не GTO и не результат солвера."
        )
    return StrategyDecision(
        action=action,
        amount_bb=amount if action in {ActionType.BET, ActionType.RAISE} else None,
        explanation=explanation,
        assumptions=["Модель недоступна или вернула ошибку, использован локальный движок."],
        source="engine",
    )


def legal_actions_for_state(state: HandState) -> list[LegalAction]:
    table = Table.__new__(Table)
    table.config = type("Cfg", (), {"player_count": len(state.players), "big_blind_bb": state.big_blind_bb})()
    table.state = state
    table.log = []
    return Table.legal_actions(table, state.actor_seat)


def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.S)
        if match:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
    raise ValueError("Модель вернула некорректный JSON")
