from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from credentials_manager import CREDENTIALS_MANAGER
from error_handler import HEALTH


@dataclass
class BigQueryResult:
    rows: list[dict[str, Any]]
    schema: list[dict[str, str]]
    sql: str
    cached: bool


class BigQueryConnector:
    def __init__(self) -> None:
        self.state = CREDENTIALS_MANAGER.load()
        self.cache: dict[str, BigQueryResult] = {}
        self.client: Any = None
        self._connect()

    def _connect(self) -> None:
        if not self.state.loaded:
            return
        try:
            from google.cloud import bigquery  # type: ignore

            self.client = bigquery.Client(project=self.state.project_id, credentials=self.state.credentials)
        except Exception as exc:
            HEALTH.record("bigquery", "warn", f"BigQuery client unavailable: {exc}", "Install google-cloud-bigquery and verify service account permissions.")

    def execute(self, sql: str, use_cache: bool = True) -> BigQueryResult:
        key = hashlib.sha1(sql.encode("utf-8")).hexdigest()
        if use_cache and key in self.cache:
            cached = self.cache[key]
            return BigQueryResult(cached.rows, cached.schema, cached.sql, True)
        if not self.client:
            raise RuntimeError("BigQuery client is not connected")
        job = self.client.query(sql)
        rows_iter = job.result()
        rows = [dict(row.items()) for row in rows_iter]
        schema = [{"name": field.name, "type": field.field_type} for field in rows_iter.schema]
        result = BigQueryResult(rows, schema, sql, False)
        self.cache[key] = result
        return result

    def build_query(self, table: str, columns: list[str] | None = None, where: str = "", limit: int = 1000) -> str:
        safe_columns = ", ".join(f"`{col}`" for col in columns) if columns else "*"
        sql = f"SELECT {safe_columns} FROM `{table}`"
        if where.strip():
            sql += f" WHERE {where.strip()}"
        sql += f" LIMIT {int(limit)}"
        return sql

    def dataframe(self, result: BigQueryResult) -> Any:
        import pandas as pd  # type: ignore

        return pd.DataFrame(result.rows)


BIGQUERY_CONNECTOR = BigQueryConnector()

