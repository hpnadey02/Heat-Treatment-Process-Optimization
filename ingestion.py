from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from chunk_optimizer import CHUNKER, TextChunk
from config import CONFIG
from error_handler import HEALTH
from parser import PARSER, ParsedDocument
from utils import discover_files, file_sha256, read_json, utc_now, write_json
from vector_store import VECTOR_MANAGER


class IngestionService:
    def __init__(self) -> None:
        self.manifest_path = CONFIG.manifest_path
        self.manifest: dict[str, Any] = read_json(self.manifest_path, {"files": {}, "last_indexed": ""})

    def scan_sources(self, include_asm: bool = True) -> list[Path]:
        roots = [CONFIG.documents_dir]
        if include_asm:
            roots.append(CONFIG.metallurgy_dir)
        return discover_files(roots)

    def changed_files(self, files: list[Path]) -> list[Path]:
        changed: list[Path] = []
        known = self.manifest.get("files", {})
        for path in files:
            try:
                digest = file_sha256(path)
                stat = path.stat()
            except Exception as exc:
                HEALTH.error("ingestion", exc, {"file": str(path)})
                continue
            record = known.get(str(path), {})
            if record.get("sha256") != digest or record.get("size") != stat.st_size:
                changed.append(path)
        return changed

    def index(self, include_asm: bool = True, force: bool = False) -> dict[str, Any]:
        files = self.scan_sources(include_asm=include_asm)
        selected = files if force else self.changed_files(files)
        chunks: list[TextChunk] = []
        parsed_docs: list[ParsedDocument] = []
        for path in selected:
            parsed = PARSER.parse(path)
            parsed_docs.append(parsed)
            chunks.extend(CHUNKER.chunk_document(parsed))

        if force:
            all_chunks: list[TextChunk] = []
            for path in files:
                parsed = PARSER.parse(path)
                all_chunks.extend(CHUNKER.chunk_document(parsed))
            backend = VECTOR_MANAGER.rebuild(all_chunks)
        else:
            VECTOR_MANAGER.add_chunks(chunks)
            backend = VECTOR_MANAGER.backend_name

        self._update_manifest(files)
        result = {
            "files_seen": len(files),
            "files_indexed": len(selected),
            "chunks_indexed": len(chunks),
            "backend": backend,
            "vector_stats": VECTOR_MANAGER.stats(),
            "indexed_at": utc_now(),
        }
        HEALTH.success("ingestion", "Ingestion completed", result)
        return result

    def index_uploaded(self, filename: str, data: bytes) -> dict[str, Any]:
        parsed = PARSER.parse_upload(filename, data)
        chunks = CHUNKER.chunk_document(parsed)
        VECTOR_MANAGER.add_chunks(chunks)
        result = {"file": filename, "chunks_indexed": len(chunks), "vector_stats": VECTOR_MANAGER.stats()}
        HEALTH.success("ingestion_upload", "Uploaded file indexed", result)
        return result

    def list_indexed_files(self) -> list[dict[str, Any]]:
        return sorted(self.manifest.get("files", {}).values(), key=lambda item: item.get("path", ""))

    def _update_manifest(self, files: list[Path]) -> None:
        records: dict[str, Any] = {}
        for path in files:
            try:
                stat = path.stat()
                records[str(path)] = {
                    "path": str(path),
                    "name": path.name,
                    "sha256": file_sha256(path),
                    "size": stat.st_size,
                    "mtime": stat.st_mtime,
                    "indexed_at": utc_now(),
                }
            except Exception as exc:
                HEALTH.error("ingestion_manifest", exc, {"file": str(path)})
        self.manifest = {"files": records, "last_indexed": utc_now()}
        write_json(self.manifest_path, self.manifest)


INGESTION = IngestionService()

