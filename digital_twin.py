from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


MATERIAL_FACTORS = {
    "EN8": 0.78,
    "EN19": 0.92,
    "EN24": 1.02,
    "4140": 0.95,
    "4340": 1.08,
    "D2": 1.25,
    "H13": 1.12,
    "AISI 1045": 0.82,
    "AISI 4140": 0.95,
}


@dataclass
class FurnaceInputs:
    material: str = "AISI 4140"
    process: str = "Quenching"
    temperature_c: float = 850.0
    soak_time_min: float = 45.0
    heating_rate_c_min: float = 8.0
    cooling_rate_c_min: float = 45.0
    atmosphere: str = "neutral"
    temper_temperature_c: float = 540.0
    temper_time_min: float = 60.0
    energy_kwh: float = 120.0


@dataclass
class DigitalTwinResult:
    predicted_hardness_hrc: float
    predicted_grain_size_astm: float
    predicted_microstructure: dict[str, float]
    predicted_residual_stress_mpa: float
    warnings: list[str]
    furnace_curve: list[dict[str, float]]


class FurnaceDigitalTwin:
    """Fast virtual furnace model used before optimization and operator review."""

    def simulate(self, inputs: FurnaceInputs) -> DigitalTwinResult:
        factor = MATERIAL_FACTORS.get(inputs.material, 0.9)
        warnings: list[str] = []
        temp = max(20.0, inputs.temperature_c)
        soak = max(1.0, inputs.soak_time_min)
        heating = max(0.1, inputs.heating_rate_c_min)
        cooling = max(0.1, inputs.cooling_rate_c_min)
        temper_temp = max(20.0, inputs.temper_temperature_c)

        austenite = self._sigmoid((temp - 760.0) / 28.0) * self._sigmoid((soak - 12.0) / 10.0)
        martensite = austenite * self._sigmoid((cooling - 28.0) / 12.0)
        bainite = austenite * (1.0 - martensite) * self._sigmoid((cooling - 8.0) / 8.0)
        pearlite = max(0.0, 1.0 - martensite - bainite) * 0.58
        ferrite = max(0.0, 1.0 - martensite - bainite - pearlite)

        temper_softening = max(0.0, (temper_temp - 180.0) / 760.0) * (0.18 + inputs.temper_time_min / 1500.0)
        raw_hardness = 18.0 + 47.0 * factor * martensite + 22.0 * bainite + 8.0 * pearlite
        predicted_hardness = max(12.0, min(68.0, raw_hardness * (1.0 - temper_softening)))

        grain_growth = math.exp(max(0.0, temp - 860.0) / 180.0) * math.sqrt(soak / 45.0)
        grain_size_astm = max(2.0, min(12.0, 9.0 - 1.2 * (grain_growth - 1.0)))
        residual_stress = max(15.0, min(950.0, 8.5 * cooling * martensite * factor))

        if temp > 930:
            warnings.append("Austenitizing temperature is high; check grain growth and decarburization risk.")
        if residual_stress > 650:
            warnings.append("Residual stress is elevated; consider staged quench or temper adjustment.")
        if martensite < 0.35 and inputs.process.lower() in {"quenching", "induction hardening"}:
            warnings.append("Cooling severity may be insufficient for hardness target.")

        microstructure = self._normalize(
            {
                "Ferrite": ferrite,
                "Pearlite": pearlite,
                "Martensite": martensite,
                "Bainite": bainite,
            }
        )
        curve = self._curve(inputs)
        return DigitalTwinResult(
            predicted_hardness_hrc=round(predicted_hardness, 2),
            predicted_grain_size_astm=round(grain_size_astm, 2),
            predicted_microstructure={k: round(v * 100.0, 2) for k, v in microstructure.items()},
            predicted_residual_stress_mpa=round(residual_stress, 1),
            warnings=warnings,
            furnace_curve=curve,
        )

    def _curve(self, inputs: FurnaceInputs) -> list[dict[str, float]]:
        ambient = 25.0
        heat_time = max(1.0, (inputs.temperature_c - ambient) / max(inputs.heating_rate_c_min, 0.1))
        total = heat_time + inputs.soak_time_min + max(1.0, (inputs.temperature_c - 80.0) / max(inputs.cooling_rate_c_min, 0.1))
        points: list[dict[str, float]] = []
        for step in range(80):
            t = total * step / 79.0
            if t <= heat_time:
                temp = ambient + inputs.heating_rate_c_min * t
            elif t <= heat_time + inputs.soak_time_min:
                temp = inputs.temperature_c
            else:
                cool_t = t - heat_time - inputs.soak_time_min
                temp = max(80.0, inputs.temperature_c - inputs.cooling_rate_c_min * cool_t)
            points.append({"time_min": round(t, 2), "temperature_c": round(temp, 2)})
        return points

    def _sigmoid(self, x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))

    def _normalize(self, values: dict[str, float]) -> dict[str, float]:
        total = sum(max(0.0, value) for value in values.values()) or 1.0
        return {key: max(0.0, value) / total for key, value in values.items()}


DIGITAL_TWIN = FurnaceDigitalTwin()

