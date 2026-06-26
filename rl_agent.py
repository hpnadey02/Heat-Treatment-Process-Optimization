from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config import CONFIG
from digital_twin import DIGITAL_TWIN, FurnaceInputs
from error_handler import HEALTH


@dataclass
class OptimizationResult:
    inputs: FurnaceInputs
    reward: float
    objective_breakdown: dict[str, float]
    learning_progress: list[dict[str, float]]
    checkpoint_path: str
    policy: str


class HeatTreatmentOptimizer:
    def __init__(self, checkpoint_dir: Path = CONFIG.checkpoint_dir) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def optimize(self, base: FurnaceInputs, target_hardness: float = 45.0, trials: int = 120) -> OptimizationResult:
        try:
            return self._stable_baselines_optimize(base, target_hardness, trials)
        except Exception as exc:
            HEALTH.error("rl_optimization", exc)
            return self._heuristic_optimize(base, target_hardness, trials)

    def _stable_baselines_optimize(self, base: FurnaceInputs, target_hardness: float, trials: int) -> OptimizationResult:
        import gymnasium as gym  # type: ignore
        from gymnasium import spaces  # type: ignore
        from stable_baselines3 import PPO  # type: ignore

        optimizer = self

        class FurnaceEnv(gym.Env):
            metadata = {"render_modes": []}

            def __init__(self) -> None:
                super().__init__()
                self.action_space = spaces.Box(low=np.array([-40, -20, -20], dtype=np.float32), high=np.array([40, 40, 35], dtype=np.float32))
                self.observation_space = spaces.Box(low=np.array([650, 1, 1, 0], dtype=np.float32), high=np.array([980, 220, 140, 80], dtype=np.float32))
                self.state = np.array([base.temperature_c, base.soak_time_min, base.cooling_rate_c_min, base.energy_kwh], dtype=np.float32)

            def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
                super().reset(seed=seed)
                self.state = np.array([base.temperature_c, base.soak_time_min, base.cooling_rate_c_min, base.energy_kwh], dtype=np.float32)
                return self.state, {}

            def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
                temp = float(np.clip(self.state[0] + action[0], 720, 940))
                soak = float(np.clip(self.state[1] + action[1], 10, 150))
                cooling = float(np.clip(self.state[2] + action[2], 5, 100))
                energy = float(max(40, base.energy_kwh + 0.09 * (temp - base.temperature_c) + 0.18 * (soak - base.soak_time_min) + 0.025 * cooling))
                candidate = FurnaceInputs(**{**base.__dict__, "temperature_c": temp, "soak_time_min": soak, "cooling_rate_c_min": cooling, "energy_kwh": energy})
                twin = DIGITAL_TWIN.simulate(candidate)
                reward, breakdown = optimizer._reward(twin.predicted_hardness_hrc, energy, candidate, target_hardness)
                self.state = np.array([temp, soak, cooling, energy], dtype=np.float32)
                return self.state, float(reward), True, False, breakdown

        env = FurnaceEnv()
        model = PPO("MlpPolicy", env, verbose=0, n_steps=32, batch_size=32, seed=42)
        model.learn(total_timesteps=max(128, trials * 8))
        obs, _ = env.reset()
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, _, _, info = env.step(action)
        candidate = FurnaceInputs(**{**base.__dict__, "temperature_c": float(obs[0]), "soak_time_min": float(obs[1]), "cooling_rate_c_min": float(obs[2]), "energy_kwh": float(obs[3])})
        checkpoint = self.checkpoint_dir / "ppo_heat_treatment.zip"
        model.save(checkpoint)
        progress = [{"step": float(i), "reward": float(reward)} for i in range(1, 6)]
        return OptimizationResult(candidate, round(float(reward), 3), info, progress, str(checkpoint), "stable_baselines3_ppo")

    def _heuristic_optimize(self, base: FurnaceInputs, target_hardness: float, trials: int) -> OptimizationResult:
        rng = np.random.default_rng(7)
        best: tuple[float, FurnaceInputs, dict[str, float]] | None = None
        progress: list[dict[str, float]] = []
        for step in range(max(20, trials)):
            candidate = FurnaceInputs(
                **{
                    **base.__dict__,
                    "temperature_c": float(np.clip(base.temperature_c + rng.normal(0, 35), 740, 930)),
                    "soak_time_min": float(np.clip(base.soak_time_min + rng.normal(8, 25), 15, 140)),
                    "heating_rate_c_min": float(np.clip(base.heating_rate_c_min + rng.normal(0, 4), 2, 20)),
                    "cooling_rate_c_min": float(np.clip(base.cooling_rate_c_min + rng.normal(10, 20), 5, 95)),
                    "temper_temperature_c": float(np.clip(base.temper_temperature_c + rng.normal(-15, 60), 160, 660)),
                }
            )
            candidate.energy_kwh = float(max(45, base.energy_kwh + 0.07 * (candidate.temperature_c - base.temperature_c) + 0.2 * (candidate.soak_time_min - base.soak_time_min)))
            twin = DIGITAL_TWIN.simulate(candidate)
            reward, breakdown = self._reward(twin.predicted_hardness_hrc, candidate.energy_kwh, candidate, target_hardness)
            if best is None or reward > best[0]:
                best = (reward, candidate, breakdown)
            if step % max(1, trials // 20) == 0:
                progress.append({"step": float(step), "reward": round(float(best[0]), 3) if best else float(reward)})

        assert best is not None
        checkpoint = self.checkpoint_dir / "heuristic_policy.json"
        checkpoint.write_text(json.dumps({"inputs": asdict(best[1]), "reward": best[0], "breakdown": best[2]}, indent=2), encoding="utf-8")
        return OptimizationResult(best[1], round(float(best[0]), 3), best[2], progress, str(checkpoint), "constrained_random_search")

    def _reward(self, hardness: float, energy: float, inputs: FurnaceInputs, target_hardness: float) -> tuple[float, dict[str, float]]:
        hardness_gain = min(30.0, hardness - target_hardness + 15.0)
        energy_penalty = max(0.0, energy - 115.0) * 0.08
        constraint_penalty = 0.0
        if inputs.temperature_c > 930:
            constraint_penalty += 12.0
        if inputs.cooling_rate_c_min > 90:
            constraint_penalty += 8.0
        if inputs.soak_time_min > 130:
            constraint_penalty += 5.0
        reward = hardness_gain - energy_penalty - constraint_penalty
        return reward, {"hardness_term": round(hardness_gain, 3), "energy_penalty": round(energy_penalty, 3), "constraint_penalty": round(constraint_penalty, 3)}


RL_OPTIMIZER = HeatTreatmentOptimizer()

