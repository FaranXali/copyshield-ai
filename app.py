"""CopyShield AI — FastAPI Web Server & REST API Entry Point.

Serves the minimalist web interface and exposes local-only analysis,
reference library, opt-in history, evaluation results, and PDF export endpoints.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from core.analyzer import CopyShieldAnalyzer
from core.chunker import chunk_text
from core.config import BASE_DIR, ensure_directories, load_config, resolve_path
from core.live_discovery import discover_live_wikipedia_snippets
from core.logger import get_logger
from core.report_generator import generate_pdf_report
from core.semantic_matcher import IndexedPassage, SemanticMatcher
from core.text_extractor import ExtractionError, extract_from_paste, extract_from_upload
from core.text_preprocessor import compute_content_hash
from database.db import DEFAULT_LOCAL_OWNER, CopyShieldDB

logger = get_logger("app")
cfg = load_config()
ensure_directories(cfg)

STATIC_DIR: Path = BASE_DIR / "static"

db = CopyShieldDB()
semantic_matcher = SemanticMatcher(cfg=cfg)
analyzer = CopyShieldAnalyzer(semantic_matcher=semantic_matcher, cfg=cfg)

app = FastAPI(
    title=cfg["app"]["name"],
    description=cfg["app"]["tagline"],
    version=cfg["app"]["version"],
    docs_url="/api/docs",
    redoc_url=None,
)

# Local single-user tool: restrict CORS to localhost origins by default.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        f"http://127.0.0.1:{cfg['app']['port']}",
        f"http://localhost:{cfg['app']['port']}",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


class PdfExportRequest(BaseModel):
    report: dict[str, Any]
    include_full_text: bool = False
    submitted_text: str | None = None


class PrivateTextReferenceRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=160)
    text: str = Field(..., min_length=20, max_length=120000)


def _load_owner_private_passages(owner_id: str = DEFAULT_LOCAL_OWNER) -> list[IndexedPassage]:
    rows = db.get_private_passages(owner_id=owner_id)
    return [
        IndexedPassage(
            chunk_id=r["chunk_id"],
            doc_id=r["doc_id"],
            title=r["title"],
            text=r["text"],
            url=r.get("url"),
            source_type=r.get("source_type", "private_user"),
            source_credibility=r.get("source_credibility", "Private User Reference"),
            license=r.get("license", "Private"),
            scope="private",
            content_hash=r.get("content_hash", ""),
        )
        for r in rows
    ]


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return service status, index readiness, and local runtime metadata."""
    manifest = semantic_matcher.get_manifest()
    index_path = resolve_path(cfg["paths"]["index_dir"]) / "copyshield.faiss"
    return {
        "status": "ok",
        "app": cfg["app"]["name"],
        "version": cfg["app"]["version"],
        "local_inference_only": True,
        "embedding_model": cfg["semantic_matching"]["model_name"],
        "index_ready": index_path.exists(),
        "indexed_passages": int(manifest.get("total_passages", 0)),
        "indexed_documents": int(manifest.get("total_documents", 0)),
        "dataset_version": manifest.get("dataset_version", "unindexed"),
    }


@app.get("/api/config")
def public_config() -> dict[str, Any]:
    """Expose non-sensitive configuration parameters to the web UI."""
    return {
        "app": {
            "name": cfg["app"]["name"],
            "tagline": cfg["app"]["tagline"],
            "version": cfg["app"]["version"],
            "disclaimer": cfg["app"]["disclaimer"],
        },
        "uploads": cfg["uploads"],
        "chunking": cfg["chunking"],
        "exact_matching": {
            "shingle_sizes": cfg["exact_matching"]["shingle_sizes"],
            "min_phrase_match_words": cfg["exact_matching"]["min_phrase_match_words"],
        },
        "semantic_matching": {
            "model_name": cfg["semantic_matching"]["model_name"],
            "default_top_k": cfg["semantic_matching"]["default_top_k"],
            "max_top_k": cfg["semantic_matching"]["max_top_k"],
        },
        "risk_scoring": cfg["risk_scoring"],
        "privacy": cfg["privacy"],
        "live_discovery": {
            "enabled": cfg["live_discovery"]["enabled"],
        },
    }


@app.post("/api/analyze")
async def analyze_content(
    text: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
    top_k: int = Form(default=5),
    save_report: bool = Form(default=False),
    include_full_text_in_save: bool = Form(default=False),
    enable_live_discovery: bool = Form(default=False),
) -> dict[str, Any]:
    """Extract content, run hybrid local similarity analysis, and return explainable report."""
    has_file = file is not None and bool(file.filename)
    has_text = text is not None and bool(text.strip())

    if not has_file and not has_text:
        raise HTTPException(
            status_code=400,
            detail="Please paste text or upload a TXT, DOCX, or selectable-text PDF file.",
        )

    try:
        if has_file and file is not None:
            content_bytes = await file.read()
            extraction = extract_from_upload(file.filename or "upload", content_bytes, cfg=cfg)
            doc_label = extraction.filename or "Uploaded document"
        else:
            extraction = extract_from_paste(text or "", cfg=cfg)
            doc_label = "Pasted text"
    except ExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    private_passages = _load_owner_private_passages(owner_id=DEFAULT_LOCAL_OWNER)

    live_passages: list[IndexedPassage] = []
    live_warning: str | None = None
    if enable_live_discovery:
        live_passages, live_warning = discover_live_wikipedia_snippets(extraction.text, cfg=cfg)

    try:
        report = analyzer.analyze(
            text=extraction.text,
            top_k=top_k,
            extra_passages=private_passages or None,
            live_passages=live_passages or None,
            document_label=doc_label,
            source_type=extraction.source_type,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Analysis failed unexpectedly")
        raise HTTPException(status_code=500, detail="An internal error occurred during analysis.") from exc

    report["live_discovery_used"] = enable_live_discovery
    report["live_discovery_warning"] = live_warning
    report["saved"] = False
    report["includes_full_text"] = False

    if save_report:
        db.save_report(
            report=report,
            consent_given=True,
            include_full_text=include_full_text_in_save,
            submitted_text=extraction.text if include_full_text_in_save else None,
            owner_id=DEFAULT_LOCAL_OWNER,
        )
        report["saved"] = True
        report["includes_full_text"] = bool(include_full_text_in_save)

    return report


@app.get("/api/reports")
def list_saved_reports() -> dict[str, Any]:
    """List saved opt-in analysis reports belonging to the current local user."""
    items = db.list_reports(owner_id=DEFAULT_LOCAL_OWNER)
    return {"reports": [item.to_dict() for item in items]}


@app.get("/api/reports/{report_id}")
def get_saved_report(report_id: str) -> dict[str, Any]:
    data = db.get_report(report_id, owner_id=DEFAULT_LOCAL_OWNER)
    if data is None:
        raise HTTPException(status_code=404, detail="Saved report not found.")
    return data


@app.delete("/api/reports/{report_id}")
def delete_saved_report(report_id: str) -> dict[str, Any]:
    deleted = db.delete_report(report_id, owner_id=DEFAULT_LOCAL_OWNER)
    if not deleted:
        raise HTTPException(status_code=404, detail="Saved report not found.")
    return {"deleted": True, "id": report_id}


@app.get("/api/reports/{report_id}/pdf")
def download_saved_report_pdf(
    report_id: str,
    include_full_text: bool = Query(default=False),
) -> Response:
    data = db.get_report(report_id, owner_id=DEFAULT_LOCAL_OWNER)
    if data is None:
        raise HTTPException(status_code=404, detail="Saved report not found.")

    pdf_bytes = generate_pdf_report(
        data,
        include_full_text=include_full_text and bool(data.get("includes_full_text")),
        full_submitted_text=data.get("submitted_text"),
    )
    filename = f"copyshield_report_{report_id[:8]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/reports/pdf")
def export_report_pdf(payload: PdfExportRequest) -> Response:
    """Generate a PDF report in memory without storing submitted content on disk."""
    pdf_bytes = generate_pdf_report(
        payload.report,
        include_full_text=payload.include_full_text,
        full_submitted_text=payload.submitted_text if payload.include_full_text else None,
    )
    rid = str(payload.report.get("analysis_id", "report"))[:8]
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="copyshield_report_{rid}.pdf"'},
    )


@app.get("/api/references")
def list_references() -> dict[str, Any]:
    """Return shared index manifest, shared doc registry, and isolated private docs."""
    manifest = semantic_matcher.get_manifest()
    shared_docs = db.list_reference_documents(scope="shared", owner_id="shared")
    private_docs = db.list_reference_documents(scope="private", owner_id=DEFAULT_LOCAL_OWNER)
    return {
        "manifest": manifest,
        "shared_documents": [d.to_dict() for d in shared_docs],
        "private_documents": [d.to_dict() for d in private_docs],
    }


@app.post("/api/references/private")
async def add_private_reference_file(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
) -> dict[str, Any]:
    """Extract and store a private user reference document isolated from the shared index."""
    content_bytes = await file.read()
    try:
        extraction = extract_from_upload(file.filename or "reference.txt", content_bytes, cfg=cfg)
    except ExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    doc_title = (title or "").strip() or (extraction.filename or "Private Reference")
    return _persist_private_doc(doc_title, extraction.text)


@app.post("/api/references/private/text")
def add_private_reference_text(payload: PrivateTextReferenceRequest) -> dict[str, Any]:
    """Add a pasted private user reference document isolated from the shared index."""
    try:
        extraction = extract_from_paste(payload.text, cfg=cfg)
    except ExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return _persist_private_doc(payload.title.strip(), extraction.text)


def _persist_private_doc(title: str, text: str) -> dict[str, Any]:
    doc_id = f"priv_{uuid.uuid4().hex[:12]}"
    content_hash = compute_content_hash(text)
    chunks = chunk_text(text, doc_id=doc_id, cfg=cfg)
    passages = [(ch.chunk_id, ch.chunk_index, ch.text) for ch in chunks]

    inserted = db.register_reference_document(
        doc_id=doc_id,
        title=title,
        source_type="private_user",
        source_credibility="Private User Reference (Isolated)",
        license_name="Private — user supplied",
        scope="private",
        content_hash=content_hash,
        word_count=len(text.split()),
        chunk_count=len(chunks),
        owner_id=DEFAULT_LOCAL_OWNER,
        passages=passages,
    )
    if not inserted:
        raise HTTPException(
            status_code=409,
            detail="An identical private reference document is already stored.",
        )

    return {
        "added": True,
        "doc_id": doc_id,
        "title": title,
        "chunk_count": len(chunks),
        "added_at": datetime.now(timezone.utc).isoformat(),
    }


@app.delete("/api/references/private/{doc_id}")
def delete_private_reference(doc_id: str) -> dict[str, Any]:
    deleted = db.delete_private_document(doc_id, owner_id=DEFAULT_LOCAL_OWNER)
    if not deleted:
        raise HTTPException(status_code=404, detail="Private reference document not found.")
    return {"deleted": True, "doc_id": doc_id}


@app.get("/api/evaluation")
def get_evaluation_results() -> dict[str, Any]:
    """Return latest reproducible evaluation benchmark results if generated."""
    eval_file = resolve_path(cfg["paths"]["evaluation_dir"]) / "eval_results.json"
    if not eval_file.exists():
        return {"available": False, "results": None}
    import json

    return {"available": True, "results": json.loads(eval_file.read_text(encoding="utf-8"))}


@app.get("/api/samples/{sample_name}")
def get_sample_input(sample_name: str) -> dict[str, str]:
    """Return safe built-in sample input text for quick academic demos."""
    allowed = {
        "verbatim": "01_verbatim_copy.txt",
        "paraphrased": "02_paraphrased.txt",
        "original": "03_original_unrelated.txt",
    }
    filename = allowed.get(sample_name)
    if not filename:
        raise HTTPException(status_code=404, detail="Sample not found.")
    sample_path = BASE_DIR / "sample_inputs" / filename
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample file missing.")
    lines = [
        line
        for line in sample_path.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith("#")
    ]
    return {"name": sample_name, "filename": filename, "text": "\n".join(lines).strip()}


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _serve_index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend bundle not found.")
    return FileResponse(index_file)


@app.get("/")
def root() -> FileResponse:
    return _serve_index()


@app.get("/{route_path:path}")
def spa_fallback(route_path: str) -> FileResponse:
    """Serve SPA shell for client-side routes while keeping /api/* clean."""
    if route_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")
    candidate = (STATIC_DIR / route_path).resolve()
    if candidate.is_file() and str(candidate).startswith(str(STATIC_DIR.resolve())):
        return FileResponse(candidate)
    return _serve_index()


if __name__ == "__main__":
    logger.info("Starting %s v%s", cfg["app"]["name"], cfg["app"]["version"])
    uvicorn.run(
        "app:app",
        host=cfg["app"]["host"],
        port=int(cfg["app"]["port"]),
        reload=False,
        log_level="info",
    )
