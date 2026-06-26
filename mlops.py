from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from config import CONFIG
from error_handler import HEALTH
from utils import utc_now, write_json


class MLOpsTracker:
    def __init__(self) -> None:
        self.local_path = CONFIG.logs_dir / "experiments.json"

    def log_experiment(self, name: str, params: dict[str, Any], metrics: dict[str, Any], artifacts: dict[str, str] | None = None) -> dict[str, Any]:
        record = {"name": name, "params": params, "metrics": metrics, "artifacts": artifacts or {}, "timestamp": utc_now()}
        self._log_mlflow(name, params, metrics, artifacts or {})
        existing = []
        if self.local_path.exists():
            try:
                import json

                existing = json.loads(self.local_path.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        existing.append(record)
        write_json(self.local_path, existing[-500:])
        return record

    def _log_mlflow(self, name: str, params: dict[str, Any], metrics: dict[str, Any], artifacts: dict[str, str]) -> None:
        try:
            import mlflow  # type: ignore

            mlflow.set_experiment("Smart Heat Treatment Optimization")
            with mlflow.start_run(run_name=name):
                mlflow.log_params(params)
                mlflow.log_metrics({key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))})
                for label, path in artifacts.items():
                    p = Path(path)
                    if p.exists():
                        mlflow.log_artifact(str(p), artifact_path=label)
        except Exception as exc:
            HEALTH.record("mlops", "warn", f"MLflow logging skipped: {exc}")


MLOPS = MLOpsTracker()

