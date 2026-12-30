"""Document text extraction and input validation for CopyShield AI.

Supports pasted text, TXT, DOCX, and selectable-text PDF files.
Original uploaded files are never persisted on disk after extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import tempfile
from typing import Any

from docx import Document
from pypdf import PdfReader

from core.config import load_config
from core.logger import get_logger
from core.text_preprocessor import normalize_whitespace

logger = get_logger("text_extractor")


class ExtractionError(ValueError):
    """User-facing error raised when input validation or text extraction fails."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ExtractionResult:
    """Extracted document content and minimal non-sensitive metadata."""

    text: str
    source_type: str  # "paste" | "txt" | "docx" | "pdf"
    filename: str | None
    char_count: int
    word_count: int
    page_count: int | None = None


def validate_upload_metadata(
    filename: str | None,
    size_bytes: int,
    cfg: dict[str, Any] | None = None,
) -> str:
    """Validate uploaded filename extension and size. Returns normalized extension."""
    config = cfg or load_config()
    uploads_cfg = config.get("uploads", {})
    allowed_ext = [e.lower() for e in uploads_cfg.get("allowed_extensions", [".txt", ".docx", ".pdf"])]
    max_mb = float(uploads_cfg.get("max_file_size_mb", 10))
    max_bytes = int(max_mb * 1024 * 1024)

    if not filename or not filename.strip():
        raise ExtractionError("Uploaded file must have a valid filename.")

    ext = Path(filename).suffix.lower()
    if ext not in allowed_ext:
        allowed_str = ", ".join(allowed_ext)
        raise ExtractionError(
            f"Unsupported file type '{ext or 'unknown'}'. Allowed formats: {allowed_str}."
        )

    if size_bytes <= 0:
        raise ExtractionError("The uploaded file is empty.")

    if size_bytes > max_bytes:
        raise ExtractionError(
            f"File exceeds the maximum allowed size of {max_mb:g} MB.",
            status_code=413,
        )

    return ext


def validate_text_content(
    text: str,
    cfg: dict[str, Any] | None = None,
) -> str:
    """Normalize and validate extracted or pasted text length."""
    config = cfg or load_config()
    uploads_cfg = config.get("uploads", {})
    min_len = int(uploads_cfg.get("min_text_length", 20))
    max_len = int(uploads_cfg.get("max_text_length", 120000))

    cleaned = normalize_whitespace(text or "")
    if len(cleaned) < min_len:
        raise ExtractionError(
            f"Please provide at least {min_len} characters of readable text for analysis."
        )
    if len(cleaned) > max_len:
        raise ExtractionError(
            f"Text exceeds the maximum length of {max_len:,} characters. Please submit a shorter excerpt."
        )
    return cleaned


def extract_from_txt_bytes(data: bytes) -> str:
    """Decode plain-text bytes safely across common encodings."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_from_docx_path(path: Path) -> str:
    """Extract paragraphs and table cell text from a DOCX file."""
    try:
        doc = Document(str(path))
    except Exception as exc:
        raise ExtractionError(
            "Unable to read this DOCX file. It may be corrupted or not a valid Word document."
        ) from exc

    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if row_text:
                parts.append(" | ".join(row_text))

    text = "\n\n".join(parts)
    if not text.strip():
        raise ExtractionError("This DOCX file contains no extractable text.")
    return text


def extract_from_pdf_bytes(data: bytes) -> tuple[str, int]:
    """Extract selectable text from a PDF file. Raises clear error on scanned/empty PDFs."""
    try:
        reader = PdfReader(BytesIO(data))
    except Exception as exc:
        raise ExtractionError(
            "Unable to read this PDF file. It may be encrypted, corrupted, or malformed."
        ) from exc

    if reader.is_encrypted:
        raise ExtractionError(
            "This PDF is password-protected. Please unlock it or paste the text directly."
        )

    page_count = len(reader.pages)
    if page_count == 0:
        raise ExtractionError("This PDF contains no pages.")

    page_texts: list[str] = []
    for page in reader.pages:
        try:
            extracted = page.extract_text() or ""
        except Exception:
            extracted = ""
        if extracted.strip():
            page_texts.append(extracted.strip())

    combined = "\n\n".join(page_texts).strip()
    if not combined:
        raise ExtractionError(
            "This PDF contains no selectable text (it may be a scanned image). "
            "OCR is not enabled in version 1. Please upload a selectable-text PDF, DOCX, or TXT file, "
            "or paste the text directly."
        )

    return combined, page_count


def extract_from_paste(text: str, cfg: dict[str, Any] | None = None) -> ExtractionResult:
    """Validate and wrap directly pasted text."""
    cleaned = validate_text_content(text, cfg=cfg)
    return ExtractionResult(
        text=cleaned,
        source_type="paste",
        filename=None,
        char_count=len(cleaned),
        word_count=len(cleaned.split()),
    )


def extract_from_upload(
    filename: str,
    content_bytes: bytes,
    cfg: dict[str, Any] | None = None,
) -> ExtractionResult:
    """Extract text from an uploaded file and guarantee immediate temp-file deletion."""
    config = cfg or load_config()
    ext = validate_upload_metadata(filename, len(content_bytes), cfg=config)
    page_count: int | None = None

    tmp_path: Path | None = None
    try:
        if ext == ".txt":
            raw_text = extract_from_txt_bytes(content_bytes)
            source_type = "txt"
        elif ext == ".docx":
            with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
                tmp.write(content_bytes)
                tmp_path = Path(tmp.name)
            raw_text = extract_from_docx_path(tmp_path)
            source_type = "docx"
        elif ext == ".pdf":
            raw_text, page_count = extract_from_pdf_bytes(content_bytes)
            source_type = "pdf"
        else:
            raise ExtractionError(f"Unsupported file format: {ext}")
    finally:
        # Privacy guarantee: always remove any temporary uploaded file immediately.
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not delete temporary file: %s", tmp_path)

    cleaned = validate_text_content(raw_text, cfg=config)
    logger.info("Extracted %d words from %s (%s)", len(cleaned.split()), source_type, Path(filename).name)
    return ExtractionResult(
        text=cleaned,
        source_type=source_type,
        filename=Path(filename).name,
        char_count=len(cleaned),
        word_count=len(cleaned.split()),
        page_count=page_count,
    )
