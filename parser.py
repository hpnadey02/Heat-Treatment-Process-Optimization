from __future__ import annotations

import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from error_handler import HEALTH
from utils import clean_text, classify_file, dataframe_to_records, mime_type


@dataclass
class ParsedElement:
    kind: str
    text: str
    page: int = 1
    heading_level: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    path: str
    name: str
    file_type: str
    mime_type: str
    metadata: dict[str, Any]
    elements: list[ParsedElement]

    @property
    def text(self) -> str:
        return "\n\n".join(element.text for element in self.elements if element.text)


class ScientificParser:
    """Parses process documents, logs, and images into structured elements."""

    def parse(self, path: Path) -> ParsedDocument:
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                return self._parse_pdf(path)
            if suffix == ".docx":
                return self._parse_docx(path)
            if suffix in {".xlsx", ".xls"}:
                return self._parse_excel(path)
            if suffix in {".csv", ".tsv"}:
                return self._parse_csv(path)
            if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
                return self._parse_image(path)
            if suffix in {".txt", ".md"}:
                return self._parse_text(path)
            return self._parse_text(path)
        except Exception as exc:
            HEALTH.error("parser", exc, {"file": str(path)})
            return ParsedDocument(
                path=str(path),
                name=path.name,
                file_type=classify_file(path),
                mime_type=mime_type(path),
                metadata={"parse_status": "failed", "error": str(exc)},
                elements=[ParsedElement(kind="note", text=f"Parser could not read {path.name}: {exc}")],
            )

    def parse_upload(self, filename: str, data: bytes) -> ParsedDocument:
        suffix = Path(filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as fh:
            fh.write(data)
            temp_path = Path(fh.name)
        parsed = self.parse(temp_path)
        parsed.name = filename
        parsed.path = filename
        parsed.metadata["uploaded"] = True
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass
        return parsed

    def _parse_pdf(self, path: Path) -> ParsedDocument:
        elements: list[ParsedElement] = []
        try:
            import fitz  # type: ignore
        except Exception:
            return self._parse_text_fallback(path, "PyMuPDF unavailable")

        with fitz.open(path) as doc:
            for page_index, page in enumerate(doc, start=1):
                blocks = page.get_text("dict", sort=False).get("blocks", [])
                page_height = float(page.rect.height)
                text_blocks: list[dict[str, Any]] = []
                for block in blocks:
                    if block.get("type") != 0:
                        continue
                    bbox = block.get("bbox", [0, 0, 0, 0])
                    y0, y1 = float(bbox[1]), float(bbox[3])
                    if y0 < page_height * 0.04 or y1 > page_height * 0.96:
                        continue
                    block_text, max_size, bold = self._extract_pdf_block(block)
                    block_text = clean_text(block_text)
                    if not block_text or self._is_noise(block_text):
                        continue
                    text_blocks.append({"bbox": bbox, "text": block_text, "size": max_size, "bold": bold})

                for block in self._reading_order(text_blocks, page.rect.width):
                    kind, level = self._classify_text(block["text"], block["size"], block["bold"])
                    metadata = self._caption_metadata(block["text"])
                    metadata["bbox"] = [round(float(v), 2) for v in block["bbox"]]
                    elements.append(
                        ParsedElement(
                            kind=kind,
                            text=block["text"],
                            page=page_index,
                            heading_level=level,
                            metadata=metadata,
                        )
                    )

        return ParsedDocument(str(path), path.name, classify_file(path), mime_type(path), {"pages": len({e.page for e in elements})}, elements)

    def _extract_pdf_block(self, block: dict[str, Any]) -> tuple[str, float, bool]:
        lines: list[str] = []
        max_size = 0.0
        bold = False
        for line in block.get("lines", []):
            pieces: list[str] = []
            for span in line.get("spans", []):
                text = span.get("text", "")
                pieces.append(text)
                max_size = max(max_size, float(span.get("size", 0)))
                font = str(span.get("font", "")).lower()
                flags = int(span.get("flags", 0))
                bold = bold or "bold" in font or bool(flags & 2**4)
            line_text = "".join(pieces).strip()
            if line_text:
                lines.append(line_text)
        return "\n".join(lines), max_size, bold

    def _reading_order(self, blocks: list[dict[str, Any]], page_width: float) -> list[dict[str, Any]]:
        if not blocks:
            return []
        left_blocks = [b for b in blocks if b["bbox"][0] < page_width * 0.48]
        right_blocks = [b for b in blocks if b["bbox"][0] >= page_width * 0.48]
        multi_column = len(left_blocks) >= 3 and len(right_blocks) >= 3
        if multi_column:
            return sorted(left_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0])) + sorted(right_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    def _parse_docx(self, path: Path) -> ParsedDocument:
        try:
            import docx  # type: ignore
        except Exception:
            return self._parse_docx_xml(path)

        document = docx.Document(path)
        elements: list[ParsedElement] = []
        for paragraph in document.paragraphs:
            text = clean_text(paragraph.text)
            if not text or self._is_noise(text):
                continue
            style = paragraph.style.name if paragraph.style else ""
            level_match = re.search(r"Heading\s+([1-6])", style, re.IGNORECASE)
            level = int(level_match.group(1)) if level_match else 0
            kind = "heading" if level else ("list" if style.lower().startswith("list") else "paragraph")
            elements.append(ParsedElement(kind=kind, text=text, heading_level=level))

        for table_index, table in enumerate(document.tables, start=1):
            rows = [[clean_text(cell.text) for cell in row.cells] for row in table.rows]
            markdown = self._table_to_markdown(rows)
            if markdown:
                elements.append(ParsedElement(kind="table", text=markdown, metadata={"table_number": table_index, "format": "markdown"}))

        metadata = {"paragraphs": len(document.paragraphs), "tables": len(document.tables)}
        return ParsedDocument(str(path), path.name, classify_file(path), mime_type(path), metadata, elements)

    def _parse_docx_xml(self, path: Path) -> ParsedDocument:
        elements: list[ParsedElement] = []
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml")
        root = ET.fromstring(xml)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        for paragraph in root.findall(".//w:p", ns):
            texts = [node.text or "" for node in paragraph.findall(".//w:t", ns)]
            text = clean_text(" ".join(texts))
            if text:
                kind, level = self._classify_text(text, 11, False)
                elements.append(ParsedElement(kind=kind, text=text, heading_level=level))
        return ParsedDocument(str(path), path.name, classify_file(path), mime_type(path), {"loader": "docx_xml"}, elements)

    def _parse_excel(self, path: Path) -> ParsedDocument:
        import pandas as pd  # type: ignore

        elements: list[ParsedElement] = []
        sheets = pd.read_excel(path, sheet_name=None)
        for sheet_name, df in sheets.items():
            df = df.dropna(how="all").dropna(axis=1, how="all")
            markdown = df.head(200).to_markdown(index=False)
            metadata = {"sheet": sheet_name, "rows": int(len(df)), "columns": list(map(str, df.columns)), "records": dataframe_to_records(df)}
            elements.append(ParsedElement(kind="table", text=markdown, metadata=metadata))
        return ParsedDocument(str(path), path.name, classify_file(path), mime_type(path), {"sheets": list(sheets.keys())}, elements)

    def _parse_csv(self, path: Path) -> ParsedDocument:
        import pandas as pd  # type: ignore

        sep = "\t" if path.suffix.lower() == ".tsv" else None
        df = pd.read_csv(path, sep=sep)
        df = df.dropna(how="all").dropna(axis=1, how="all")
        metadata = {"rows": int(len(df)), "columns": list(map(str, df.columns)), "records": dataframe_to_records(df)}
        text = df.head(300).to_markdown(index=False)
        return ParsedDocument(str(path), path.name, classify_file(path), mime_type(path), metadata, [ParsedElement(kind="table", text=text, metadata=metadata)])

    def _parse_image(self, path: Path) -> ParsedDocument:
        text = ""
        metadata: dict[str, Any] = {"image_path": str(path)}
        try:
            from PIL import Image  # type: ignore

            image = Image.open(path)
            metadata.update({"width": image.width, "height": image.height, "mode": image.mode})
            try:
                import pytesseract  # type: ignore

                text = clean_text(pytesseract.image_to_string(image))
            except Exception:
                text = ""
        except Exception as exc:
            metadata["image_error"] = str(exc)

        if not text:
            text = f"Image file {path.name}; use the microstructure agent for quantitative phase estimation."
        return ParsedDocument(str(path), path.name, classify_file(path), mime_type(path), metadata, [ParsedElement(kind="image", text=text, metadata=metadata)])

    def _parse_text(self, path: Path) -> ParsedDocument:
        text = path.read_text(encoding="utf-8", errors="ignore")
        elements: list[ParsedElement] = []
        current_heading = 0
        for block in re.split(r"\n\s*\n", text):
            block = clean_text(block)
            if not block:
                continue
            kind, level = self._classify_text(block, 11, False)
            current_heading = level or current_heading
            elements.append(ParsedElement(kind=kind, text=block, heading_level=level or current_heading))
        return ParsedDocument(str(path), path.name, classify_file(path), mime_type(path), {"loader": "text"}, elements)

    def _parse_text_fallback(self, path: Path, reason: str) -> ParsedDocument:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            text = f"{path.name} could not be parsed directly. Reason: {reason}"
        return ParsedDocument(str(path), path.name, classify_file(path), mime_type(path), {"fallback_reason": reason}, [ParsedElement(kind="raw", text=clean_text(text))])

    def _table_to_markdown(self, rows: list[list[str]]) -> str:
        rows = [row for row in rows if any(cell for cell in row)]
        if not rows:
            return ""
        width = max(len(row) for row in rows)
        padded = [row + [""] * (width - len(row)) for row in rows]
        header = padded[0]
        separator = ["---"] * width
        body = padded[1:] if len(padded) > 1 else []
        return "\n".join("| " + " | ".join(row) + " |" for row in [header, separator, *body])

    def _classify_text(self, text: str, size: float, bold: bool) -> tuple[str, int]:
        stripped = text.strip()
        if re.match(r"^\s*(figure|fig\.|table)\s+\d+", stripped, re.IGNORECASE):
            return "caption", 0
        if stripped.startswith(("- ", "* ", "1.", "2.", "3.")):
            return "list", 0
        if len(stripped) < 120 and (bold or size >= 14 or stripped.isupper()):
            if re.match(r"^\d+(\.\d+){0,3}\s+", stripped):
                depth = stripped.split()[0].count(".") + 1
                return "heading", min(depth, 3)
            return "heading", 2 if size < 18 else 1
        if re.search(r"=|Arrhenius|TTT|CCT|martensite|austenite|diffusion", stripped, re.IGNORECASE):
            return "scientific_text", 0
        return "paragraph", 0

    def _caption_metadata(self, text: str) -> dict[str, Any]:
        metadata: dict[str, Any] = {}
        fig = re.search(r"(fig(?:ure)?\.?\s*[0-9A-Za-z.-]+)", text, re.IGNORECASE)
        table = re.search(r"(table\s*[0-9A-Za-z.-]+)", text, re.IGNORECASE)
        if fig:
            metadata["figure_number"] = fig.group(1)
        if table:
            metadata["table_number"] = table.group(1)
        return metadata

    def _is_noise(self, text: str) -> bool:
        stripped = text.strip()
        if len(stripped) <= 2:
            return True
        if re.fullmatch(r"page\s+\d+|\d+", stripped, re.IGNORECASE):
            return True
        if re.fullmatch(r"[A-Z\s]{2,20}", stripped) and stripped.lower() in {"confidential", "draft"}:
            return True
        return False


PARSER = ScientificParser()

