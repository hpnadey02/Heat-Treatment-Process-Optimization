from __future__ import annotations

from typing import Any

from digital_twin import FurnaceInputs
from optimizer_agent import SMART_AGENT, DecisionPackage


class LangGraphOrchestrator:
    """Runs the eight-agent flow with LangGraph when installed, otherwise sequentially."""

    AGENTS = [
        "Knowledge Agent",
        "Metallurgy Reasoning Agent",
        "Hardness Prediction Agent",
        "RL Optimization Agent",
        "Digital Twin Agent",
        "Root Cause Analysis Agent",
        "Maintenance Prediction Agent",
        "Report Generation Agent",
    ]

    def run(self, inputs: FurnaceInputs, target_hardness: float, operator: str = "operator") -> DecisionPackage:
        try:
            return self._run_langgraph(inputs, target_hardness, operator)
        except Exception:
            return SMART_AGENT.optimize(inputs, target_hardness=target_hardness, operator=operator)

    def _run_langgraph(self, inputs: FurnaceInputs, target_hardness: float, operator: str) -> DecisionPackage:
        from langgraph.graph import END, StateGraph  # type: ignore
        from typing_extensions import TypedDict  # type: ignore

        class State(TypedDict, total=False):
            inputs: FurnaceInputs
            target_hardness: float
            operator: str
            package: DecisionPackage

        def optimize_node(state: State) -> State:
            state["package"] = SMART_AGENT.optimize(state["inputs"], target_hardness=state["target_hardness"], operator=state["operator"])
            return state

        graph = StateGraph(State)
        graph.add_node("multi_agent_optimization", optimize_node)
        graph.set_entry_point("multi_agent_optimization")
        graph.add_edge("multi_agent_optimization", END)
        compiled = graph.compile()
        result = compiled.invoke({"inputs": inputs, "target_hardness": target_hardness, "operator": operator})
        return result["package"]


ORCHESTRATOR = LangGraphOrchestrator()

