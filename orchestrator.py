"""Оркестратор мультиагентного учебного разбора."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from agents import AgentResult, CriticAgent, MathAgent, ReportAgent, StateAgent, StrategyAgent
from llm import LMStudioClient
from models import HandState
from storage import Storage
from strategy import legal_actions_for_state


@dataclass
class OrchestratorResult:
    request_id: str
    ok: bool
    math: dict
    decision: dict
    trace: list[dict] = field(default_factory=list)
    report: str = ""
    error: str = ""


class Orchestrator:
    def __init__(
        self,
        client: LMStudioClient | None,
        storage: Storage | None = None,
        iterations: int = 4000,
        seed: int = 42,
    ) -> None:
        self.state_agent = StateAgent()
        self.math_agent = MathAgent(iterations=iterations, seed=seed)
        self.strategy_agent = StrategyAgent(client)
        self.critic_agent = CriticAgent()
        self.report_agent = ReportAgent()
        self.storage = storage
        self.client = client

    def cancel(self) -> None:
        if self.client:
            self.client.cancel()

    def analyze(
        self,
        state: HandState,
        range_spec: str = "random",
        use_llm: bool = True,
        request_id: str | None = None,
    ) -> OrchestratorResult:
        request_id = request_id or uuid4().hex
        trace: list[AgentResult] = []
        state_result = self.state_agent.run(state)
        trace.append(state_result)
        if not state_result.ok:
            return OrchestratorResult(request_id, False, {}, {}, _trace(trace), error=state_result.summary)

        math_result = self.math_agent.run(state, range_spec=range_spec)
        trace.append(math_result)
        if not math_result.ok:
            return OrchestratorResult(request_id, False, {}, {}, _trace(trace), error=math_result.summary)

        strategy_result = self.strategy_agent.run(state, math_result.payload, request_id, use_llm=use_llm)
        trace.append(strategy_result)
        critic_result = self.critic_agent.run(state, strategy_result.payload, math_result.payload)
        trace.append(critic_result)
        report_result = self.report_agent.run(trace)
        trace.append(report_result)

        decision = critic_result.payload.get("decision") or strategy_result.payload.get("decision") or {}
        if decision and math_result.payload:
            decision = dict(decision)
            decision["hero_equity"] = math_result.payload.get("hero_equity")
            decision["pot_odds"] = math_result.payload.get("pot_odds")
            decision["call_ev_bb"] = math_result.payload.get("call_ev_bb")
            decision["equity_exact"] = math_result.payload.get("equity_exact")
            decision["equity_label"] = math_result.payload.get("equity_label")
            if not legal_actions_for_state(state):
                decision["action"] = None
                decision["amount_bb"] = None
        result = OrchestratorResult(
            request_id=request_id,
            ok=state_result.ok and math_result.ok and critic_result.ok,
            math=math_result.payload,
            decision=decision,
            trace=_trace(trace),
            report=report_result.summary,
            error="" if critic_result.ok else critic_result.summary,
        )
        if self.storage:
            self.storage.save_hand(state)
            self.storage.save_analysis(
                state.hand_id,
                {
                    "request_id": request_id,
                    "hero_equity": math_result.payload.get("hero_equity"),
                    "decision": decision,
                    "math": math_result.payload,
                    "trace": result.trace,
                },
            )
        return result


def _trace(items: list[AgentResult]) -> list[dict]:
    return [{"name": item.name, "ok": item.ok, "summary": item.summary} for item in items]
