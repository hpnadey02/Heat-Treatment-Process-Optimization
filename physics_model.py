from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from digital_twin import FurnaceInputs
from error_handler import HEALTH


@dataclass
class PhysicsPrediction:
    diffusion_index: float
    transformation_constraint_score: float
    phase_balance: dict[str, float]
    notes: list[str]


class PhysicsInformedModel:
    def __init__(self) -> None:
        self.net: Any = None
        self.device = "cpu"
        self._init_torch_model()

    def _init_torch_model(self) -> None:
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore

            class TinyPINN(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.layers = nn.Sequential(nn.Linear(5, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 4), nn.Sigmoid())

                def forward(self, x: Any) -> Any:
                    return self.layers(x)

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.net = TinyPINN().to(self.device)
        except Exception as exc:
            self.net = None
            HEALTH.record("physics_model", "warn", f"PyTorch unavailable; using analytical kinetics fallback: {exc}")

    def predict(self, inputs: FurnaceInputs) -> PhysicsPrediction:
        temp_k = inputs.temperature_c + 273.15
        activation_j_mol = 142_000.0
        gas_constant = 8.314
        diffusion = math.exp(-activation_j_mol / (gas_constant * temp_k)) * max(1.0, inputs.soak_time_min) * 1e8
        cooling = max(0.1, inputs.cooling_rate_c_min)
        martensite = 1.0 / (1.0 + math.exp(-(cooling - 32.0) / 9.0))
        bainite = (1.0 - martensite) * (1.0 / (1.0 + math.exp(-(cooling - 8.0) / 6.0)))
        pearlite = max(0.0, 1.0 - martensite - bainite) * 0.65
        ferrite = max(0.0, 1.0 - martensite - bainite - pearlite)
        total = martensite + bainite + pearlite + ferrite or 1.0
        phases = {
            "Ferrite": round(ferrite / total * 100.0, 2),
            "Pearlite": round(pearlite / total * 100.0, 2),
            "Martensite": round(martensite / total * 100.0, 2),
            "Bainite": round(bainite / total * 100.0, 2),
        }
        temp_ok = 760 <= inputs.temperature_c <= 930
        cooling_ok = cooling <= 95
        score = 100.0 - (0 if temp_ok else 25) - (0 if cooling_ok else 15) - max(0.0, 12.0 - diffusion)
        notes = []
        if not temp_ok:
            notes.append("Austenitizing temperature is outside the default steel heat-treatment envelope.")
        if not cooling_ok:
            notes.append("Cooling rate may create high residual stress or distortion.")
        if diffusion < 10:
            notes.append("Soak may be too short for stable diffusion and section equalization.")
        return PhysicsPrediction(round(diffusion, 3), round(max(0.0, min(100.0, score)), 2), phases, notes)


PHYSICS_MODEL = PhysicsInformedModel()

