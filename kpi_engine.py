from __future__ import annotations

from dataclasses import dataclass

from digital_twin import FurnaceInputs


@dataclass
class KPIResult:
    energy_savings_pct: float
    cycle_time_reduction_pct: float
    hardness_improvement_pct: float
    cost_reduction_pct: float
    co2_reduction_pct: float
    furnace_utilization_pct: float


class KPIEngine:
    def calculate(self, baseline: FurnaceInputs, optimized: FurnaceInputs, baseline_hardness: float, optimized_hardness: float) -> KPIResult:
        baseline_cycle = self._cycle_time(baseline)
        optimized_cycle = self._cycle_time(optimized)
        energy_savings = self._pct_change(baseline.energy_kwh, optimized.energy_kwh, invert=True)
        cycle_reduction = self._pct_change(baseline_cycle, optimized_cycle, invert=True)
        hardness_gain = self._pct_change(baseline_hardness, optimized_hardness, invert=False)
        cost_reduction = 0.72 * energy_savings + 0.28 * cycle_reduction
        co2_reduction = energy_savings
        utilization = max(0.0, min(100.0, 100.0 - optimized_cycle / max(1.0, baseline_cycle) * 18.0 + cycle_reduction * 0.45))
        return KPIResult(
            round(energy_savings, 2),
            round(cycle_reduction, 2),
            round(hardness_gain, 2),
            round(cost_reduction, 2),
            round(co2_reduction, 2),
            round(utilization, 2),
        )

    def _cycle_time(self, inputs: FurnaceInputs) -> float:
        heat_time = max(1.0, (inputs.temperature_c - 25.0) / max(0.1, inputs.heating_rate_c_min))
        cool_time = max(1.0, (inputs.temperature_c - 80.0) / max(0.1, inputs.cooling_rate_c_min))
        return heat_time + inputs.soak_time_min + cool_time + inputs.temper_time_min

    def _pct_change(self, baseline: float, value: float, invert: bool) -> float:
        if baseline == 0:
            return 0.0
        change = (baseline - value) / baseline * 100.0 if invert else (value - baseline) / baseline * 100.0
        return max(-100.0, min(100.0, change))


KPI_ENGINE = KPIEngine()

