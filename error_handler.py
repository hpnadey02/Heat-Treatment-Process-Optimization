from __future__ import annotations

import json
import logging
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from config import CONFIG


T = TypeVar("T")


@dataclass
class HealthEvent:
    timestamp: str
    stage: str
    status: str
    message: str
    fix_suggestion: str = ""
    details: dict[str, Any] | None = None


class RecoveryAdvisor:
    RULES = {
        "embedding": "Switch to fallback embedding model or deterministic local embeddings.",
        "llm": "Switch provider in order: Vertex AI, Groq, Gemini, Hugging Face, local fallback.",
        "parser": "Use alternate loader and preserve raw text for manual review.",
        "retrieval": "Increase top-k, enable MMR reranking, and retry with broader metadata filters.",
        "gpu": "Retry on CPU with smaller batch size.",
        "rl": "Reset policy, clip actions, and restart from the best checkpoint.",
        "cloud": "Validate credentials.json, project ID, IAM roles, and network availability.",
        "default": "Inspect the logged error and retry after correcting the failing stage input.",
    }

    @classmethod
    def suggest(cls, stage: str, error: Exception | str) -> str:
        stage_lower = stage.lower()
        for key, suggestion in cls.RULES.items():
            if key != "default" and key in stage_lower:
                return suggestion
        text = str(error).lower()
        if "cuda" in text or "out of memory" in text:
            return cls.RULES["gpu"]
        if "timeout" in text:
            return cls.RULES["llm"]
        return cls.RULES["default"]


class HealthMonitor:
    def __init__(self, log_dir: Path = CONFIG.logs_dir) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.events: list[HealthEvent] = []
        self.logger = logging.getLogger("smart_heat_treatment")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.FileHandler(self.log_dir / "system.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.logger.addHandler(handler)

    def record(
        self,
        stage: str,
        status: str,
        message: str,
        fix_suggestion: str = "",
        details: dict[str, Any] | None = None,
    ) -> HealthEvent:
        event = HealthEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            stage=stage,
            status=status,
            message=message,
            fix_suggestion=fix_suggestion,
            details=details,
        )
        self.events.append(event)
        level = logging.ERROR if status.lower() == "error" else logging.INFO
        self.logger.log(level, json.dumps(asdict(event), default=str))
        self._persist_events()
        return event

    def success(self, stage: str, message: str, details: dict[str, Any] | None = None) -> HealthEvent:
        return self.record(stage, "ok", message, details=details)

    def error(self, stage: str, error: Exception, details: dict[str, Any] | None = None) -> HealthEvent:
        trace = traceback.format_exc(limit=8)
        payload = {"traceback": trace}
        if details:
            payload.update(details)
        return self.record(stage, "error", str(error), RecoveryAdvisor.suggest(stage, error), payload)

    def latest(self, limit: int = 50) -> list[HealthEvent]:
        return self.events[-limit:]

    def dashboard_rows(self) -> list[dict[str, Any]]:
        return [asdict(event) for event in self.latest()]

    def _persist_events(self) -> None:
        path = self.log_dir / "health_events.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump([asdict(e) for e in self.events[-500:]], fh, indent=2, default=str)


HEALTH = HealthMonitor()


def failure_safe(stage: str, default: T | None = None) -> Callable[[Callable[..., T]], Callable[..., T | None]]:
    def decorator(func: Callable[..., T]) -> Callable[..., T | None]:
        def wrapper(*args: Any, **kwargs: Any) -> T | None:
            try:
                result = func(*args, **kwargs)
                HEALTH.success(stage, f"{stage} completed")
                return result
            except Exception as exc:
                HEALTH.error(stage, exc)
                return default

        return wrapper

    return decorator


def run_stage(stage: str, func: Callable[[], T], default: T) -> T:
    try:
        result = func()
        HEALTH.success(stage, f"{stage} completed")
        return result
    except Exception as exc:
        HEALTH.error(stage, exc)
        return default

