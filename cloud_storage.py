from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from credentials_manager import CREDENTIALS_MANAGER
from error_handler import HEALTH


@dataclass
class StorageObjectInfo:
    bucket: str
    name: str
    generation: str
    size: int
    metadata: dict[str, Any]


class CloudStorageConnector:
    def __init__(self) -> None:
        self.state = CREDENTIALS_MANAGER.load()
        self.client: Any = None
        self._connect()

    def _connect(self) -> None:
        if not self.state.loaded:
            return
        try:
            from google.cloud import storage  # type: ignore

            self.client = storage.Client(project=self.state.project_id, credentials=self.state.credentials)
        except Exception as exc:
            HEALTH.record("cloud_storage", "warn", f"Cloud Storage client unavailable: {exc}", "Install google-cloud-storage and verify IAM permissions.")

    def upload(self, bucket_name: str, local_path: str | Path, blob_name: str, metadata: dict[str, str] | None = None) -> StorageObjectInfo:
        if not self.client:
            raise RuntimeError("Cloud Storage client is not connected")
        bucket = self.client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        blob.metadata = metadata or {}
        blob.upload_from_filename(str(local_path))
        blob.reload()
        return StorageObjectInfo(bucket_name, blob.name, str(blob.generation), int(blob.size or 0), dict(blob.metadata or {}))

    def download(self, bucket_name: str, blob_name: str, local_path: str | Path) -> str:
        if not self.client:
            raise RuntimeError("Cloud Storage client is not connected")
        path = Path(local_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.client.bucket(bucket_name).blob(blob_name).download_to_filename(str(path))
        return str(path)

    def list_objects(self, bucket_name: str, prefix: str = "") -> list[StorageObjectInfo]:
        if not self.client:
            raise RuntimeError("Cloud Storage client is not connected")
        objects = []
        for blob in self.client.list_blobs(bucket_name, prefix=prefix):
            objects.append(StorageObjectInfo(bucket_name, blob.name, str(blob.generation), int(blob.size or 0), dict(blob.metadata or {})))
        return objects


CLOUD_STORAGE = CloudStorageConnector()

