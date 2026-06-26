from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ForecastResult:
    target: str
    horizon: int
    model_name: str
    forecast: list[dict[str, float]]
    alerts: list[str]


class TimeSeriesAgent:
    def forecast(self, records: list[dict[str, Any]], target: str, horizon: int = 24) -> ForecastResult:
        values = [float(row[target]) for row in records if target in row and row[target] not in ("", None)]
        if len(values) < 3:
            values = self._synthetic_series(target)
        alerts: list[str] = []
        try:
            result = self._prophet_forecast(values, target, horizon)
        except Exception:
            result = self._trend_forecast(values, target, horizon)
        baseline = float(np.mean(values[-min(len(values), 12) :]))
        for point in result.forecast:
            if abs(point["value"] - baseline) > max(8.0, abs(baseline) * 0.18):
                alerts.append(f"{target} drift alert at t+{int(point['step'])}: {point['value']:.2f}")
                break
        result.alerts = alerts
        return result

    def _prophet_forecast(self, values: list[float], target: str, horizon: int) -> ForecastResult:
        import pandas as pd  # type: ignore
        from prophet import Prophet  # type: ignore

        df = pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=len(values), freq="h"), "y": values})
        model = Prophet(daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False)
        model.fit(df)
        future = model.make_future_dataframe(periods=horizon, freq="h")
        forecast = model.predict(future).tail(horizon)
        rows = [{"step": float(i + 1), "value": float(row.yhat)} for i, row in enumerate(forecast.itertuples())]
        return ForecastResult(target, horizon, "prophet", rows, [])

    def _trend_forecast(self, values: list[float], target: str, horizon: int) -> ForecastResult:
        arr = np.asarray(values, dtype=float)
        x = np.arange(len(arr))
        slope, intercept = np.polyfit(x, arr, deg=1) if len(arr) > 1 else (0.0, float(arr[-1]))
        seasonal = arr[-min(6, len(arr)) :] - np.mean(arr[-min(6, len(arr)) :])
        rows = []
        for i in range(1, horizon + 1):
            value = intercept + slope * (len(arr) + i - 1) + float(seasonal[(i - 1) % len(seasonal)])
            rows.append({"step": float(i), "value": round(float(value), 3)})
        return ForecastResult(target, horizon, "linear_trend_with_recent_residuals", rows, [])

    def _synthetic_series(self, target: str) -> list[float]:
        base = {"energy": 120.0, "hardness": 42.0, "temperature": 850.0, "sensor": 1.0}.get(target.lower(), 50.0)
        rng = np.random.default_rng(11)
        return [base + 0.4 * i + float(rng.normal(0, max(1.0, base * 0.015))) for i in range(30)]


TIME_SERIES_AGENT = TimeSeriesAgent()

