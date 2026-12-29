"""Специализированные агенты учебного ассистента."""

from __future__ import annotations

from dataclasses import dataclass, field

from engine import critic_contradiction, engine_decision
from llm import LLMError, LMStudioClient
from math_engine import (
    call_ev_bb,
    describe_draws,
    describe_made_hand,
    equity_vs_hands,
    equity_vs_range,
    next_card_impacts,
    next_card_impacts_vs_range,
    pot_odds,
    stack_to_pot_ratio,
)
from models import ActionType, CardError, HandState, ensure_unique
from strategy import (
    SYSTEM_PROMPT,
    StrategyDecision,
    build_user_prompt,
    fallback_decision,
    legal_actions_for_state,
    parse_decision,
    validate_decision,
)


@dataclass
class AgentResult:
    name: str
    ok: bool
    summary: str
    payload: dict = field(default_factory=dict)


class StateAgent:
    name = "state"

    def run(self, state: HandState) -> AgentResult:
        try:
            hero = state.hero()
            if len(hero.hole_cards) != 2:
                raise CardError("Поле hero.cards: нужны две карты героя")
            if len(state.board) not in {0, 3, 4, 5}:
                raise CardError("Поле board: нужно 0, 3, 4 или 5 карт")
            ensure_unique(state.known_cards(include_hidden=state.mode.value == "simulator"))
            if state.pot_bb < 0:
                raise ValueError("Поле pot_bb: банк не может быть отрицательным")
            return AgentResult(self.name, True, "Состояние корректно", {"hand_id": state.hand_id})
        except Exception as exc:  # noqa: BLE001
            return AgentResult(self.name, False, str(exc))


class MathAgent:
    name = "math"

    def __init__(self, iterations: int = 4000, seed: int = 42) -> None:
        self.iterations = iterations
        self.seed = seed

    def run(self, state: HandState, range_spec: str = "random") -> AgentResult:
        try:
            hero = state.hero()
            to_call = 0.0
            if state.actor_seat is not None:
                to_call = state.to_call_bb(hero.seat)
            odds = pot_odds(state.pot_bb, to_call, state.pot_includes_current_bets)
            visible_opponents = [
                player.hole_cards
                for player in state.players
                if not player.is_hero and player.cards_visible and len(player.hole_cards) == 2 and not player.folded
            ]
            live_opponents = [p for p in state.players if not p.is_hero and not p.folded]
            opponent_count = max(1, len(live_opponents))
            next_card_note = ""
            study_mode = (
                state.mode.value == "simulator"
                and bool(visible_opponents)
                and len(visible_opponents) == len([p for p in live_opponents if len(p.hole_cards) == 2])
            )
            if study_mode:
                equity = equity_vs_hands(hero.hole_cards, visible_opponents, state.board, seed=self.seed)
                impacts = next_card_impacts(hero.hole_cards, visible_opponents, state.board, seed=self.seed)
                if equity.exact:
                    next_card_note = "Следующие карты посчитаны точно при известных картах локального симулятора."
                else:
                    next_card_note = (
                        "Карты симулятора известны, но пространство бордов слишком велико: "
                        "equity и следующие карты — оценка Monte Carlo, не точное значение."
                    )
            else:
                equity = equity_vs_range(
                    hero.hole_cards,
                    state.board,
                    range_spec=range_spec,
                    opponents=opponent_count,
                    iterations=self.iterations,
                    seed=self.seed,
                )
                impacts = next_card_impacts_vs_range(
                    hero.hole_cards,
                    state.board,
                    range_spec=range_spec,
                    opponents=opponent_count,
                    iterations=min(250, max(80, self.iterations // 8)),
                    seed=self.seed,
                )
                next_card_note = (
                    "Следующие карты против диапазона: оценка Monte Carlo / range estimate, не точное значение."
                )
            ev_call = call_ev_bb(equity.hero_equity, state.pot_bb, to_call) if to_call else 0.0
            draws = describe_draws(hero.hole_cards, state.board)
            villain_stacks = [player.stack_bb for player in live_opponents]
            effective_stack = None
            spr = None
            if villain_stacks and state.pot_bb > 0:
                effective_stack = min(hero.stack_bb, min(villain_stacks))
                spr = stack_to_pot_ratio(effective_stack, state.pot_bb)
            payload = {
                "made_hand": describe_made_hand(hero.hole_cards, state.board),
                "pot_bb": state.pot_bb,
                "to_call_bb": to_call,
                "pot_odds": odds.threshold,
                "pot_odds_formula": odds.formula,
                "hero_equity": equity.hero_equity,
                "equity_method": equity.method,
                "equity_exact": equity.exact,
                "equity_label": "точная" if equity.exact else "оценка",
                "study_mode": study_mode,
                "equity_iterations": equity.iterations,
                "equity_seed": equity.seed,
                "equity_notes": equity.notes,
                "equity_text": equity.as_text(),
                "call_ev_bb": ev_call,
                "hero_stack_bb": hero.stack_bb,
                "effective_stack_bb": effective_stack,
                "spr": spr,
                "draws": draws.draws,
                "outs": draws.outs,
                "out_count": draws.out_count,
                "rule_of_2_pct": draws.rule_of_2_pct,
                "rule_of_4_pct": draws.rule_of_4_pct,
                "draw_notes": draws.notes,
                "next_card_note": next_card_note,
                "next_cards": [
                    {
                        "card": item.card,
                        "probability": item.probability,
                        "hero_equity": item.hero_equity,
                        "delta": item.delta,
                        "method": item.method,
                        "exact": item.exact,
                    }
                    for item in impacts[:8]
                ],
                "danger_cards": [
                    {
                        "card": item.card,
                        "probability": item.probability,
                        "hero_equity": item.hero_equity,
                        "delta": item.delta,
                        "method": item.method,
                        "exact": item.exact,
                    }
                    for item in list(reversed(impacts[-5:]))
                ]
                if impacts
                else [],
            }
            method = "точный перебор" if equity.exact else "оценка Monte Carlo"
            summary = (
                f"{payload['made_hand']}; equity {equity.hero_equity * 100:.1f}% ({method}); "
                f"pot odds {odds.threshold * 100:.1f}%"
            )
            return AgentResult(self.name, True, summary, payload)
        except Exception as exc:  # noqa: BLE001
            return AgentResult(self.name, False, str(exc))


class StrategyAgent:
    name = "strategy"

    def __init__(self, client: LMStudioClient | None) -> None:
        self.client = client

    def run(self, state: HandState, math_payload: dict, request_id: str, use_llm: bool = True) -> AgentResult:
        legal = legal_actions_for_state(state)
        engine = engine_decision(state, math_payload, legal)
        if not use_llm or self.client is None:
            return AgentResult(
                self.name,
                True,
                engine.explanation,
                {"decision": _decision_dump(engine), "legal": _legal_dump(legal), "engine": _decision_dump(engine)},
            )
        try:
            prompt = build_user_prompt(state, math_payload, legal, engine)
            response = self.client.complete(SYSTEM_PROMPT, prompt, request_id)
            llm_decision = parse_decision(response.text)
            llm_decision = validate_decision(llm_decision, legal) if legal else llm_decision
            if _same_engine_action(llm_decision, engine):
                merged = StrategyDecision(
                    action=engine.action,
                    amount_bb=engine.amount_bb,
                    explanation=llm_decision.explanation,
                    assumptions=_unique_notes(list(engine.assumptions) + list(llm_decision.assumptions)),
                    source="engine+llm",
                    raw=response.text,
                )
                return AgentResult(
                    self.name,
                    True,
                    merged.explanation,
                    {
                        "decision": _decision_dump(merged),
                        "legal": _legal_dump(legal),
                        "engine": _decision_dump(engine),
                        "raw": response.text,
                    },
                )
            engine.explanation = (
                f"{engine.explanation} Объяснение модели заменено: модель предложила "
                f"{llm_decision.action.value}, движок оставляет {engine.action.value}."
            )
            engine.source = "engine"
            return AgentResult(
                self.name,
                True,
                engine.explanation,
                {
                    "decision": _decision_dump(engine),
                    "legal": _legal_dump(legal),
                    "engine": _decision_dump(engine),
                    "llm_action": llm_decision.action.value,
                    "raw": response.text,
                    "model_replaced": True,
                },
            )
        except (LLMError, ValueError) as exc:
            decision = fallback_decision(state, legal, math_payload)
            kind = getattr(exc, "kind", "bad_response")
            return AgentResult(
                self.name,
                False,
                f"{exc}. Показано решение движка.",
                {
                    "decision": _decision_dump(decision),
                    "legal": _legal_dump(legal),
                    "engine": _decision_dump(engine),
                    "error_kind": kind,
                    "error": str(exc),
                },
            )


class CriticAgent:
    name = "critic"

    def run(self, state: HandState, strategy_payload: dict, math_payload: dict | None = None) -> AgentResult:
        legal = legal_actions_for_state(state)
        math_payload = math_payload or {}
        engine = engine_decision(state, math_payload, legal)
        raw = strategy_payload.get("decision") or {}
        try:
            hidden_leak = False
            for player in state.players:
                if not player.is_hero and not player.cards_visible and player.hole_cards:
                    hidden_leak = True
            if hidden_leak and state.mode.value != "simulator":
                return AgentResult(
                    self.name,
                    False,
                    "Обнаружены скрытые карты вне симулятора",
                    {"decision": _decision_dump(engine), "engine": _decision_dump(engine)},
                )
            decision = _decision_from_raw(raw)
            reason = critic_contradiction(decision, engine, math_payload, legal)
            if reason:
                engine.explanation = f"{engine.explanation} Критик заменил решение: {reason}."
                engine.source = "engine"
                return AgentResult(
                    self.name,
                    True,
                    f"Критик заменил решение: {reason}",
                    {
                        "decision": _decision_dump(engine),
                        "engine": _decision_dump(engine),
                        "replaced": True,
                        "reason": reason,
                    },
                )
            decision.action = engine.action
            decision.amount_bb = engine.amount_bb
            return AgentResult(
                self.name,
                True,
                "Решение допустимо и согласовано с движком",
                {"decision": _decision_dump(decision), "engine": _decision_dump(engine)},
            )
        except Exception as exc:  # noqa: BLE001
            engine.explanation = f"{engine.explanation} Критик отклонил решение: {exc}."
            return AgentResult(
                self.name,
                True,
                f"Критик заменил решение: {exc}",
                {
                    "decision": _decision_dump(engine),
                    "engine": _decision_dump(engine),
                    "replaced": True,
                    "reason": str(exc),
                },
            )


class ReportAgent:
    name = "report"

    def run(self, results: list[AgentResult]) -> AgentResult:
        lines = [f"{item.name}: {item.summary}" for item in results]
        return AgentResult(self.name, all(item.ok or item.name == "strategy" for item in results), "\n".join(lines), {"trace": lines})


def _legal_dump(legal) -> list[dict]:
    return [
        {"action": item.action.value, "min_amount_bb": item.min_amount_bb, "max_amount_bb": item.max_amount_bb}
        for item in legal
    ]


def _decision_dump(decision: StrategyDecision) -> dict:
    return {
        "action": decision.action.value,
        "amount_bb": decision.amount_bb,
        "explanation": decision.explanation,
        "assumptions": decision.assumptions,
        "source": decision.source,
    }


def _decision_from_raw(raw: dict) -> StrategyDecision:
    action = raw.get("action")
    if isinstance(action, str):
        action = ActionType(action)
    if not isinstance(action, ActionType):
        raise ValueError("Нет действия для проверки критиком")
    return StrategyDecision(
        action=action,
        amount_bb=raw.get("amount_bb"),
        explanation=raw.get("explanation", ""),
        assumptions=raw.get("assumptions") or [],
        source=raw.get("source", "unknown"),
    )


def _unique_notes(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _same_engine_action(llm_decision: StrategyDecision, engine: StrategyDecision) -> bool:
    if llm_decision.action != engine.action:
        return False
    if engine.action in {ActionType.BET, ActionType.RAISE}:
        if llm_decision.amount_bb is None or engine.amount_bb is None:
            return False
        return abs(llm_decision.amount_bb - engine.amount_bb) <= 0.051
    return True
