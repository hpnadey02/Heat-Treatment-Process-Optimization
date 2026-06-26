from __future__ import annotations

from dataclasses import asdict

import numpy as np

from digital_twin import DIGITAL_TWIN, FurnaceInputs, MATERIAL_FACTORS


class SyntheticDataGenerator:
    def generate_heat_treatment_cycles(self, n: int = 200) -> list[dict[str, float | str]]:
        rng = np.random.default_rng(24)
        materials = list(MATERIAL_FACTORS.keys())
        cycles = []
        for _ in range(n):
            inputs = FurnaceInputs(
                material=str(rng.choice(materials)),
                process=str(rng.choice(["Annealing", "Normalizing", "Quenching", "Tempering", "Carburizing", "Nitriding", "Induction Hardening"])),
                temperature_c=float(rng.uniform(740, 940)),
                soak_time_min=float(rng.uniform(15, 140)),
                heating_rate_c_min=float(rng.uniform(2, 18)),
                cooling_rate_c_min=float(rng.uniform(3, 95)),
                atmosphere=str(rng.choice(["neutral", "endothermic", "vacuum", "nitrogen", "carburizing"])),
                temper_temperature_c=float(rng.uniform(160, 660)),
                temper_time_min=float(rng.uniform(30, 180)),
                energy_kwh=float(rng.uniform(60, 260)),
            )
            twin = DIGITAL_TWIN.simulate(inputs)
            row = asdict(inputs)
            row["hardness_hrc"] = twin.predicted_hardness_hrc
            row["grain_size_astm"] = twin.predicted_grain_size_astm
            row["residual_stress_mpa"] = twin.predicted_residual_stress_mpa
            cycles.append(row)
        return cycles

    def generate_cooling_curve(self, start_temp: float = 850.0, cooling_rate: float = 45.0, points: int = 80) -> list[dict[str, float]]:
        rows = []
        for idx in range(points):
            time_min = idx * 2.0
            temp = max(25.0, start_temp - cooling_rate * (1 - np.exp(-idx / 18.0)) * idx / 10.0)
            rows.append({"time_min": round(float(time_min), 2), "temperature_c": round(float(temp), 2)})
        return rows


SYNTHETIC_DATA = SyntheticDataGenerator()

