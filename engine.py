"""Детерминированное решение учебного движка по числам математики.

Источник истины для рекомендуемого действия. Это сравнение equity, pot odds,
EV колла, легальных действий и стека. Это не GTO и не солвер.
"""

from __future__ import annotations

from models import ActionType, HandState, LegalAction
from strategy import StrategyDecision, legal_actions_for_state

# Критик заменяет колл, если equity ниже порога больше чем на эту величину.
EQUITY_CALL_MARGIN = 0.02
# Критик заменяет фолд, если equity выше порога больше чем на эту величину.
EQUITY_FOLD_MARGIN = 0.02
# Вэлью-бет без ставки перед героем: equity не ниже порога.
VALUE_BET_EQUITY = 0.60
# Вэлью-рейз против ставки: equity не ниже порога.
VALUE_RAISE_EQUITY = 0.70
# Доля банка для размера ставки / рейза до ограничения легальным диапазоном.
BET_POT_FRACTION = 0.66
RAISE_POT_FRACTION = 0.75


def engine_decision(
    state: HandState,
    math_payload: dict,
    legal: list[LegalAction] | None = None,
) -> StrategyDecision:
    """Выбрать только легальное действие и объяснить его числами движка."""
    legal = list(legal if legal is not None else legal_actions_for_state(state))
    equity = _as_float(math_payload.get("hero_equity"), 0.0)
    threshold = _as_float(math_payload.get("pot_odds"), 0.0)
    to_call = _as_float(math_payload.get("to_call_bb"), 0.0)
    call_ev = math_payload.get("call_ev_bb")
    if call_ev is None:
        pot = _as_float(math_payload.get("pot_bb"), state.pot_bb)
        call_ev = equity * (pot + to_call) - to_call if to_call else 0.0
    else:
        call_ev = float(call_ev)
    exact = bool(math_payload.get("equity_exact"))
    equity_kind = "точная equity" if exact else "оценка equity"
    kinds = {item.action: item for item in legal}

    if not legal:
        explanation = (
            f"Решение движка (математика, не GTO): ход недоступен. "
            f"{equity_kind} {equity * 100:.1f}%, порог колла {threshold * 100:.1f}%, "
            f"EV колла {call_ev:.2f} BB."
        )
        return StrategyDecision(
            action=ActionType.CHECK,
            amount_bb=None,
            explanation=explanation,
            assumptions=_assumptions(math_payload, exact),
            source="engine",
        )

    action, amount, reason = _choose(state, kinds, equity, threshold, to_call, call_ev)
    explanation = (
        f"Решение движка (математика, не GTO): {equity_kind} {equity * 100:.1f}%, "
        f"порог колла {threshold * 100:.1f}%, EV колла {call_ev:.2f} BB. "
        f"{reason} Рекомендуется {action.value}"
        + (f" до {amount:.2f} BB." if amount is not None else ".")
    )
    return StrategyDecision(
        action=action,
        amount_bb=amount if action in {ActionType.BET, ActionType.RAISE} else None,
        explanation=explanation,
        assumptions=_assumptions(math_payload, exact),
        source="engine",
    )


def critic_contradiction(
    decision: StrategyDecision,
    engine: StrategyDecision,
    math_payload: dict,
    legal: list[LegalAction],
) -> str | None:
    """Вернуть причину замены, если действие незаконно или явно спорит с движком."""
    allowed = {item.action: item for item in legal}
    equity = _as_float(math_payload.get("hero_equity"), 0.0)
    threshold = _as_float(math_payload.get("pot_odds"), 0.0)
    to_call = _as_float(math_payload.get("to_call_bb"), 0.0)
    kinds = {item.action for item in legal}

    if (
        to_call > 0
        and decision.action in {ActionType.CALL, ActionType.RAISE, ActionType.BET, ActionType.ALL_IN}
        and equity + 1e-12 < threshold - EQUITY_CALL_MARGIN
        and engine.action == ActionType.FOLD
    ):
        return (
            f"колл при equity {equity * 100:.1f}% ниже порога {threshold * 100:.1f}% "
            f"больше чем на {EQUITY_CALL_MARGIN * 100:.0f} п.п."
        )
    if to_call <= 0 and ActionType.CHECK in kinds and decision.action == ActionType.FOLD:
        return "фолд при бесплатном чеке"
    if (
        to_call > 0
        and decision.action == ActionType.FOLD
        and equity > threshold + EQUITY_FOLD_MARGIN
        and engine.action != ActionType.FOLD
    ):
        return (
            f"фолд при equity {equity * 100:.1f}% выше порога {threshold * 100:.1f}% "
            f"больше чем на {EQUITY_FOLD_MARGIN * 100:.0f} п.п."
        )
    if decision.action not in allowed:
        if not legal:
            return None
        return f"недопустимое действие {decision.action.value}"
    spec = allowed[decision.action]
    if decision.action in {ActionType.BET, ActionType.RAISE}:
        if decision.amount_bb is None:
            return "для bet/raise нет amount_bb"
        if spec.min_amount_bb is not None and decision.amount_bb + 1e-9 < spec.min_amount_bb:
            return "размер ставки меньше минимума"
        if spec.max_amount_bb is not None and decision.amount_bb - 1e-9 > spec.max_amount_bb:
            return "размер ставки больше максимума"
    if decision.action != engine.action:
        return (
            f"действие {decision.action.value} не совпадает с решением движка {engine.action.value}"
        )
    if (
        decision.action in {ActionType.BET, ActionType.RAISE}
        and engine.amount_bb is not None
        and decision.amount_bb is not None
        and abs(decision.amount_bb - engine.amount_bb) > 0.051
    ):
        return "размер ставки не совпадает с решением движка"
    return None


def _choose(
    state: HandState,
    kinds: dict[ActionType, LegalAction],
    equity: float,
    threshold: float,
    to_call: float,
    call_ev: float,
) -> tuple[ActionType, float | None, str]:
    hero = state.hero()
    if to_call <= 0:
        if equity >= VALUE_BET_EQUITY and ActionType.BET in kinds:
            size = _sized_amount(kinds[ActionType.BET], state.pot_bb * BET_POT_FRACTION)
            return (
                ActionType.BET,
                size,
                f"Чек бесплатный, но equity достаточна для вэлью-бета "
                f"(порог движка {VALUE_BET_EQUITY * 100:.0f}%).",
            )
        if ActionType.CHECK in kinds:
            return ActionType.CHECK, None, "Ставки перед героем нет, чек бесплатный."
        if ActionType.BET in kinds:
            size = _sized_amount(kinds[ActionType.BET], max(state.big_blind_bb, state.pot_bb * BET_POT_FRACTION))
            return ActionType.BET, size, "Чек недоступен, движок ставит минимально допустимый размер."
        if ActionType.ALL_IN in kinds:
            return ActionType.ALL_IN, None, "Других продолжений нет, остаётся олл-ин."
        action = next(iter(kinds))
        return action, None, "Выбрано единственное доступное действие."

    continue_ok = equity + 1e-12 >= threshold and call_ev + 1e-12 >= 0
    if continue_ok and equity >= VALUE_RAISE_EQUITY and ActionType.RAISE in kinds:
        spec = kinds[ActionType.RAISE]
        desired = max(state.current_bet_bb + state.pot_bb * RAISE_POT_FRACTION, spec.min_amount_bb or 0.0)
        size = _sized_amount(spec, desired)
        return (
            ActionType.RAISE,
            size,
            f"Equity выше порога колла и порога вэлью-рейза {VALUE_RAISE_EQUITY * 100:.0f}%.",
        )
    if continue_ok and ActionType.CALL in kinds:
        return ActionType.CALL, None, "Equity не ниже порога колла, EV колла не отрицательный."
    if continue_ok and ActionType.ALL_IN in kinds:
        return ActionType.ALL_IN, None, "Полный колл недоступен из-за стека, equity покрывает порог."
    if continue_ok and ActionType.CHECK in kinds:
        return ActionType.CHECK, None, "Колл не требуется."
    if ActionType.FOLD in kinds:
        if equity + 1e-12 < threshold:
            return ActionType.FOLD, None, "Equity ниже порога колла, продолжение невыгодно по текущим pot odds."
        return ActionType.FOLD, None, "EV колла отрицательный, движок сбрасывает."
    if ActionType.CHECK in kinds:
        return ActionType.CHECK, None, "Фолд недоступен, выбран чек."
    if ActionType.CALL in kinds and hero.stack_bb > 0:
        return ActionType.CALL, None, "Фолд недоступен, выбран вынужденный колл."
    if ActionType.ALL_IN in kinds:
        return ActionType.ALL_IN, None, "Фолд недоступен, выбран олл-ин."
    action = next(iter(kinds))
    return action, None, "Выбрано единственное доступное действие."


def _sized_amount(spec: LegalAction, desired: float) -> float:
    low = spec.min_amount_bb if spec.min_amount_bb is not None else desired
    high = spec.max_amount_bb if spec.max_amount_bb is not None else desired
    sized = min(high, max(low, desired))
    return round(sized, 2)


def _assumptions(math_payload: dict, exact: bool) -> list[str]:
    notes = [
        "Рекомендуемое действие считает движок по equity, pot odds, EV колла, легальным действиям и стеку.",
        "Это учебная математика, не GTO и не солвер.",
    ]
    if exact:
        notes.append("Equity получена точным перебором известных карт симулятора.")
    else:
        notes.append("Equity — оценка Monte Carlo / диапазона, не точное значение.")
    for item in math_payload.get("equity_notes") or []:
        notes.append(str(item))
    return notes


def _as_float(value, default: float) -> float:
    if value is None:
        return default
    return float(value)
