from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config import CONFIG
from digital_twin import FurnaceInputs, MATERIAL_FACTORS
from error_handler import HEALTH


FEATURES = [
    "temperature_c",
    "soak_time_min",
    "heating_rate_c_min",
    "cooling_rate_c_min",
    "temper_temperature_c",
    "temper_time_min",
    "energy_kwh",
    "material_factor",
]


@dataclass
class HardnessPrediction:
    hardness_hrc: float
    model_name: str
    confidence: float


class FormulaHardnessModel:
    def predict(self, x: np.ndarray) -> np.ndarray:
        temp, soak, heating, cooling, temper, temper_time, energy, factor = x.T
        hard = 16 + 0.025 * (temp - 720) + 0.055 * soak + 0.42 * cooling + 24 * factor
        hard -= 0.018 * np.maximum(0, temper - 180) + 0.006 * temper_time
        hard -= 0.012 * np.maximum(0, energy - 150)
        return np.clip(hard, 12, 68)


class HardnessPredictor:
    def __init__(self, model_path: Path = CONFIG.model_dir / "hardness_model.pkl") -> None:
        self.model_path = model_path
        self.model: Any = FormulaHardnessModel()
        self.model_name = "physics_formula"
        self.load()

    def load(self) -> None:
        if not self.model_path.exists():
            return
        try:
            with self.model_path.open("rb") as fh:
                payload = pickle.load(fh)
            self.model = payload["model"]
            self.model_name = payload.get("model_name", type(self.model).__name__)
        except Exception as exc:
            HEALTH.error("hardness_model_load", exc)

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with self.model_path.open("wb") as fh:
            pickle.dump({"model": self.model, "model_name": self.model_name, "features": FEATURES}, fh)

    def train_from_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        x_rows: list[list[float]] = []
        y: list[float] = []
        for row in records:
            target = self._row_value(row, ["hardness", "hardness_hrc", "hrc", "measured_hardness"])
            if target is None:
                continue
            x_rows.append(self._features_from_mapping(row))
            y.append(float(target))
        if len(y) < 8:
            synth = self.synthetic_training_data(240)
            x_rows = synth["x"].tolist()
            y = synth["y"].tolist()
        x = np.asarray(x_rows, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        try:
            from xgboost import XGBRegressor  # type: ignore

            model = XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.06, subsample=0.9, objective="reg:squarederror", random_state=42)
            model.fit(x, y_arr)
            self.model = model
            self.model_name = "xgboost"
        except Exception:
            try:
                from sklearn.ensemble import RandomForestRegressor  # type: ignore

                model = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42)
                model.fit(x, y_arr)
                self.model = model
                self.model_name = "random_forest"
            except Exception as exc:
                HEALTH.error("hardness_model_train", exc)
                self.model = FormulaHardnessModel()
                self.model_name = "physics_formula"
        self.save()
        preds = np.asarray(self.model.predict(x), dtype=float)
        rmse = float(np.sqrt(np.mean((preds - y_arr) ** 2)))
        mae = float(np.mean(np.abs(preds - y_arr)))
        return {"model_name": self.model_name, "samples": int(len(y_arr)), "rmse": round(rmse, 3), "mae": round(mae, 3), "saved_to": str(self.model_path)}

    def predict(self, inputs: FurnaceInputs | dict[str, Any]) -> HardnessPrediction:
        features = np.asarray([self._features_from_mapping(inputs)], dtype=float)
        try:
            value = float(np.asarray(self.model.predict(features)).ravel()[0])
            confidence = 0.84 if self.model_name != "physics_formula" else 0.62
        except Exception as exc:
            HEALTH.error("hardness_model_predict", exc)
            value = float(FormulaHardnessModel().predict(features)[0])
            confidence = 0.55
        return HardnessPrediction(round(max(8.0, min(72.0, value)), 2), self.model_name, confidence)

    def synthetic_training_data(self, n: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(42)
        x = np.zeros((n, len(FEATURES)))
        y = np.zeros(n)
        materials = list(MATERIAL_FACTORS.values())
        for i in range(n):
            temp = rng.uniform(760, 930)
            soak = rng.uniform(15, 120)
            heating = rng.uniform(3, 18)
            cooling = rng.uniform(5, 85)
            temper = rng.uniform(160, 650)
            temper_time = rng.uniform(30, 180)
            energy = rng.uniform(70, 260)
            factor = rng.choice(materials)
            x[i] = [temp, soak, heating, cooling, temper, temper_time, energy, factor]
            y[i] = FormulaHardnessModel().predict(x[i : i + 1])[0] + rng.normal(0, 1.7)
        return {"x": x, "y": np.clip(y, 12, 68)}

    def _features_from_mapping(self, row: FurnaceInputs | dict[str, Any]) -> list[float]:
        if isinstance(row, FurnaceInputs):
            data = row.__dict__
        else:
            data = row
        material = str(data.get("material", "AISI 4140"))
        return [
            float(data.get("temperature_c", data.get("temperature", 850))),
            float(data.get("soak_time_min", data.get("soak_time", 45))),
            float(data.get("heating_rate_c_min", data.get("heating_rate", 8))),
            float(data.get("cooling_rate_c_min", data.get("cooling_rate", 45))),
            float(data.get("temper_temperature_c", data.get("temper_temperature", 540))),
            float(data.get("temper_time_min", data.get("temper_time", 60))),
            float(data.get("energy_kwh", data.get("energy", 120))),
            float(data.get("material_factor", MATERIAL_FACTORS.get(material, 0.9))),
        ]

    def _row_value(self, row: dict[str, Any], names: list[str]) -> float | None:
        lowered = {str(k).lower(): v for k, v in row.items()}
        for name in names:
            if name in lowered and lowered[name] not in ("", None):
                return float(lowered[name])
        return None


HARDNESS_PREDICTOR = HardnessPredictor()

