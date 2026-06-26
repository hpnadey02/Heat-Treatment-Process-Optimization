from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from digital_twin import DIGITAL_TWIN, FurnaceInputs
from hardness_model import HARDNESS_PREDICTOR
from kpi_engine import KPI_ENGINE, KPIResult
from llm_router import LLM_ROUTER, LLMResponse
from mlops import MLOPS
from physics_model import PHYSICS_MODEL
from retriever import RETRIEVER, RetrievalResult
from rl_agent import RL_OPTIMIZER, OptimizationResult
from utils import utc_now, write_json
from config import CONFIG


@dataclass
class ControlAction:
    parameter: str
    current_value: float | str
    recommended_value: float | str
    reason: str


@dataclass
class DecisionPackage:
    baseline: dict[str, Any]
    optimized: dict[str, Any]
    baseline_twin: dict[str, Any]
    optimized_twin: dict[str, Any]
    hardness_prediction: dict[str, Any]
    physics_prediction: dict[str, Any]
    kpis: dict[str, Any]
    control_actions: list[dict[str, Any]]
    retrieval_citations: list[dict[str, Any]]
    explanation: dict[str, Any]
    approval_gate: dict[str, Any]
    rl: dict[str, Any]


class SmartHeatTreatmentAgent:
    def optimize(self, baseline: FurnaceInputs, target_hardness: float = 45.0, operator: str = "operator") -> DecisionPackage:
        baseline_twin = DIGITAL_TWIN.simulate(baseline)
        rag_query = f"ASM SOP heat treatment {baseline.material} {baseline.process} hardness energy cooling tempering TTT CCT"
        retrievals = RETRIEVER.query(rag_query, top_k=12)
        rl_result = RL_OPTIMIZER.optimize(baseline, target_hardness=target_hardness)
        optimized = rl_result.inputs
        optimized_twin = DIGITAL_TWIN.simulate(optimized)
        hardness_prediction = HARDNESS_PREDICTOR.predict(optimized)
        physics_prediction = PHYSICS_MODEL.predict(optimized)
        kpis = KPI_ENGINE.calculate(baseline, optimized, baseline_twin.predicted_hardness_hrc, optimized_twin.predicted_hardness_hrc)
        actions = self._control_actions(baseline, optimized)
        decision_for_llm = {
            "baseline": asdict(baseline),
            "optimized": asdict(optimized),
            "predicted_hardness_hrc": optimized_twin.predicted_hardness_hrc,
            "kpis": asdict(kpis),
            "control_actions": [asdict(action) for action in actions],
            "warnings": optimized_twin.warnings,
        }
        explanation = LLM_ROUTER.explain_decision(decision_for_llm, retrievals)
        package = DecisionPackage(
            baseline=asdict(baseline),
            optimized=asdict(optimized),
            baseline_twin=asdict(baseline_twin),
            optimized_twin=asdict(optimized_twin),
            hardness_prediction=asdict(hardness_prediction),
            physics_prediction=asdict(physics_prediction),
            kpis=asdict(kpis),
            control_actions=[asdict(action) for action in actions],
            retrieval_citations=self._citations(retrievals),
            explanation=asdict(explanation),
            approval_gate=self._approval_gate(operator),
            rl=asdict(rl_result),
        )
        report_path = CONFIG.reports_dir / f"decision_{utc_now().replace(':', '').replace('.', '')}.json"
        write_json(report_path, asdict(package))
        MLOPS.log_experiment(
            "heat_treatment_optimization",
            {"material": baseline.material, "process": baseline.process, "policy": rl_result.policy},
            {"reward": rl_result.reward, **asdict(kpis), "hardness_hrc": optimized_twin.predicted_hardness_hrc},
            {"decision_report": str(report_path), "rl_checkpoint": rl_result.checkpoint_path},
        )
        return package

    def record_human_decision(self, package: DecisionPackage, decision: str, operator: str, modification: dict[str, Any] | None = None) -> dict[str, Any]:
        log = {
            "timestamp": utc_now(),
            "operator": operator,
            "decision": decision,
            "modification": modification or {},
            "optimized": package.optimized,
            "control_actions": package.control_actions,
        }
        path = CONFIG.logs_dir / "operator_approvals.json"
        existing: list[dict[str, Any]] = []
        if path.exists():
            try:
                import json

                existing = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        existing.append(log)
        write_json(path, existing[-1000:])
        return log

    def _control_actions(self, baseline: FurnaceInputs, optimized: FurnaceInputs) -> list[ControlAction]:
        actions: list[ControlAction] = []
        comparisons = [
            ("temperature_c", "Tune austenitizing temperature for phase transformation and grain control."),
            ("soak_time_min", "Balance diffusion completion against cycle time and energy use."),
            ("heating_rate_c_min", "Adjust ramp rate to reduce thermal gradients."),
            ("cooling_rate_c_min", "Set cooling severity to reach hardness target without excessive stress."),
            ("temper_temperature_c", "Temper to relieve stress while preserving hardness."),
        ]
        for field, reason in comparisons:
            old = getattr(baseline, field)
            new = getattr(optimized, field)
            if abs(float(old) - float(new)) >= 0.5:
                actions.append(ControlAction(field, round(float(old), 3), round(float(new), 3), reason))
        return actions

    def _approval_gate(self, operator: str) -> dict[str, Any]:
        return {
            "required": True,
            "status": "pending",
            "operator": operator,
            "allowed_actions": ["approve", "reject", "modify"],
            "message": "RL recommendations are advisory. No autonomous furnace write-back is performed before approval.",
        }

    def _citations(self, retrievals: list[RetrievalResult]) -> list[dict[str, Any]]:
        return [
            {
                "document_name": item.metadata.get("document_name", ""),
                "page_number": item.metadata.get("page", ""),
                "chunk_id": item.chunk_id,
                "retrieval_score": round(item.score, 4),
                "volume": item.metadata.get("volume", ""),
                "chapter": item.metadata.get("chapter", ""),
                "section": item.metadata.get("section", ""),
            }
            for item in retrievals
        ]


SMART_AGENT = SmartHeatTreatmentAgent()

