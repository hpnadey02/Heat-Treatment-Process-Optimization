from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class MicrostructureResult:
    phases: dict[str, float]
    method: str
    asm_comparison: str
    confidence: float
    notes: list[str]


class MicrostructureAnalysisAgent:
    def analyze(self, image_path: str | Path) -> MicrostructureResult:
        path = Path(image_path)
        notes: list[str] = []
        try:
            import cv2  # type: ignore

            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError("Image could not be loaded")
            image = cv2.resize(image, (512, 512))
            mean = float(np.mean(image))
            std = float(np.std(image))
            dark = float(np.mean(image < max(60, mean - std * 0.5)))
            bright = float(np.mean(image > min(220, mean + std * 0.8)))
            edges = cv2.Canny(image, 60, 160)
            edge_density = float(np.mean(edges > 0))
            martensite = min(0.75, edge_density * 4.4 + dark * 0.25)
            pearlite = min(0.65, dark * 0.72 + edge_density * 1.1)
            ferrite = min(0.6, bright * 0.85 + max(0.0, 0.25 - edge_density))
            bainite = max(0.0, 1.0 - martensite - pearlite - ferrite)
            phases = self._normalize({"Ferrite": ferrite, "Pearlite": pearlite, "Martensite": martensite, "Bainite": bainite})
            method = "opencv_texture_proxy"
            confidence = 0.58
        except Exception as exc:
            notes.append(f"Image model unavailable: {exc}")
            phases = {"Ferrite": 20.0, "Pearlite": 35.0, "Martensite": 35.0, "Bainite": 10.0}
            method = "engineering_prior"
            confidence = 0.35

        comparison = self.compare_to_asm(phases)
        return MicrostructureResult(phases, method, comparison, confidence, notes)

    def compare_to_asm(self, phases: dict[str, float]) -> str:
        martensite = phases.get("Martensite", 0.0)
        bainite = phases.get("Bainite", 0.0)
        pearlite = phases.get("Pearlite", 0.0)
        if martensite >= 55:
            return "Consistent with quenched steel microstructures commonly compared against ASM martensite references."
        if bainite >= 25:
            return "Consistent with intermediate cooling or austempering signatures; compare with ASM bainite plates."
        if pearlite >= 45:
            return "Consistent with normalized or slow-cooled pearlitic structures; verify lamellar spacing against ASM charts."
        return "Mixed phase balance; confirm etching, magnification, and alloy-specific ASM plate before release."

    def _normalize(self, raw: dict[str, float]) -> dict[str, float]:
        total = sum(max(0.0, value) for value in raw.values()) or 1.0
        return {key: round(max(0.0, value) / total * 100.0, 2) for key, value in raw.items()}


MICROSTRUCTURE_AGENT = MicrostructureAnalysisAgent()

