"""Build and update CopyShield AI's local FAISS reference index.

Sources supported:
1. Permitted public English Wikipedia articles (via official MediaWiki API, CC BY-SA 4.0).
2. Permitted public news sample / AG News CSV if present or optional HuggingFace/URL download.
3. Administrator-approved TXT documents placed inside `data/references/`.

Features:
- Cleans and normalizes text
- Deduplicates documents by SHA-256 normalized content hash
- Splits into overlapping 3-sentence chunks (1-sentence overlap)
- Encodes locally on CPU with `all-MiniLM-L6-v2`
- Writes FAISS index (`data/index/copyshield.faiss`), metadata (`metadata.json`),
  provenance manifest (`manifest.json`), and syncs SQLite `reference_documents`
- Scales cleanly from a small starter corpus toward 20,000-50,000 passages via batching

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --fetch-wikipedia --fetch-news
    python scripts/build_index.py --local-only
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Any

# Ensure project root is importable when run directly as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests

from core.chunker import chunk_text
from core.config import ensure_directories, load_config, resolve_path
from core.logger import get_logger
from core.semantic_matcher import FaissSemanticIndex, IndexedPassage, get_default_embedder
from core.text_preprocessor import compute_content_hash, normalize_whitespace, tokenize_words
from database.db import CopyShieldDB

logger = get_logger("build_index")

# Curated starter Wikipedia topics relevant to IPR, CS, research methodology, and science
DEFAULT_WIKI_TOPICS = [
    "Copyright",
    "Copyright law of India",
    "Fair dealing",
    "Intellectual property",
    "Plagiarism",
    "Patent",
    "Trademark",
    "Open-source license",
    "Creative Commons license",
    "Artificial intelligence",
    "Natural language processing",
    "Information retrieval",
    "Research methodology",
    "Peer review",
    "Academic publishing",
    "Machine learning",
    "Climate change",
    "Renewable energy",
    "Cybersecurity",
    "Data privacy",
]


def load_admin_txt_documents(references_dir: Path) -> list[dict[str, Any]]:
    """Load administrator-approved .txt reference files from data/references/."""
    docs: list[dict[str, Any]] = []
    if not references_dir.exists():
        return docs

    for txt_path in sorted(references_dir.glob("*.txt")):
        raw = txt_path.read_text(encoding="utf-8", errors="replace")
        # Support optional lightweight metadata header lines starting with '#'
        title = txt_path.stem.replace("_", " ").replace("-", " ").title()
        url = None
        license_name = "Administrator-approved reference (verify original license)"
        credibility = "Curated Local Reference"
        source_type = "admin_txt"

        body_lines: list[str] = []
        in_header = True
        for line in raw.splitlines():
            stripped = line.strip()
            if in_header and stripped.startswith("#"):
                meta_line = stripped[1:].strip()
                if ":" in meta_line:
                    key, val = meta_line.split(":", 1)
                    k = key.strip().lower()
                    v = val.strip()
                    if k == "title" and v:
                        title = v
                    elif k == "url" and v:
                        url = v
                    elif k == "license" and v:
                        license_name = v
                    elif k == "credibility" and v:
                        credibility = v
                    elif k == "source_type" and v:
                        source_type = v
                continue
            in_header = False
            body_lines.append(line)

        cleaned = normalize_whitespace("\n".join(body_lines))
        if len(cleaned) < 40:
            continue

        docs.append(
            {
                "doc_id": f"admin::{txt_path.stem}",
                "title": title,
                "url": url,
                "source_type": source_type,
                "source_credibility": credibility,
                "license": license_name,
                "text": cleaned,
            }
        )
    logger.info("Loaded %d local reference TXT document(s) from %s", len(docs), references_dir)
    return docs


def fetch_wikipedia_articles(
    topics: list[str],
    cfg: dict[str, Any],
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Fetch public English Wikipedia article extracts via official MediaWiki API (CC BY-SA 4.0)."""
    api_url = str(cfg.get("live_discovery", {}).get("wikipedia_api_url", "https://en.wikipedia.org/w/api.php"))
    user_agent = str(cfg.get("live_discovery", {}).get("user_agent", "CopyShieldAI-AcademicResearch/1.0"))
    docs: list[dict[str, Any]] = []

    for topic in topics:
        params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "exsectionformat": "plain",
            "exchars": 6000,
            "titles": topic,
            "redirects": 1,
            "format": "json",
            "utf8": 1,
        }
        try:
            resp = requests.get(api_url, params=params, headers={"User-Agent": user_agent}, timeout=timeout)
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for page_id, page_data in pages.items():
                if str(page_id).startswith("-"):
                    continue
                title = str(page_data.get("title", topic)).strip()
                extract = normalize_whitespace(str(page_data.get("extract", "")))
                if len(extract) < 120:
                    continue
                docs.append(
                    {
                        "doc_id": f"wiki::{page_id}",
                        "title": title,
                        "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                        "source_type": "wikipedia",
                        "source_credibility": "Public Encyclopedia (CC BY-SA 4.0)",
                        "license": "CC BY-SA 4.0 (Wikipedia)",
                        "text": extract,
                    }
                )
        except Exception as exc:
            logger.warning("Skipping Wikipedia topic '%s': %s", topic, exc)
        time.sleep(0.35)

    logger.info("Fetched %d Wikipedia article(s).", len(docs))
    return docs


def load_ag_news_csv(raw_dir: Path, max_rows: int = 500) -> list[dict[str, Any]]:
    """Load AG News public CSV rows if placed at data/raw/ag_news.csv (title,description)."""
    csv_path = raw_dir / "ag_news.csv"
    if not csv_path.exists():
        return []

    docs: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        for idx, row in enumerate(reader):
            if idx >= max_rows:
                break
            if len(row) == 3:
                _label, title, desc = row
            elif len(row) == 2:
                title, desc = row
            else:
                continue
            if idx == 0 and title.lower() in ("title", "headline"):
                continue
            text = normalize_whitespace(f"{title}. {desc}")
            if len(text) < 40:
                continue
            docs.append(
                {
                    "doc_id": f"agnews::{idx}",
                    "title": normalize_whitespace(title)[:120] or f"AG News Item {idx}",
                    "url": None,
                    "source_type": "news",
                    "source_credibility": "Public News Corpus (AG News)",
                    "license": "Research/Academic Use (AG News dataset terms)",
                    "text": text,
                }
            )
    logger.info("Loaded %d AG News record(s) from %s", len(docs), csv_path)
    return docs


def fetch_public_news_rss(max_items: int = 20, timeout: float = 8.0) -> list[dict[str, Any]]:
    """Optional compliant public RSS snippet fetch (BBC World Technology/Science feed)."""
    import xml.etree.ElementTree as ET

    feeds = [
        ("https://feeds.bbci.co.uk/news/technology/rss.xml", "BBC Technology RSS"),
        ("https://feeds.bbci.co.uk/news/science_and_environment/rss.xml", "BBC Science RSS"),
    ]
    docs: list[dict[str, Any]] = []
    for feed_url, source_label in feeds:
        try:
            resp = requests.get(
                feed_url,
                headers={"User-Agent": "CopyShieldAI-AcademicResearch/1.0"},
                timeout=timeout,
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for idx, item in enumerate(root.findall(".//item")):
                if len(docs) >= max_items:
                    break
                title = normalize_whitespace(item.findtext("title") or "")
                desc = normalize_whitespace(item.findtext("description") or "")
                link = (item.findtext("link") or "").strip() or None
                text = normalize_whitespace(f"{title}. {desc}")
                if len(text) < 40:
                    continue
                docs.append(
                    {
                        "doc_id": f"news::{abs(hash((source_label, title))) % 10**10}_{idx}",
                        "title": title or source_label,
                        "url": link,
                        "source_type": "news",
                        "source_credibility": f"Public News Feed Snippet ({source_label})",
                        "license": "Headlines/RSS summary snippet only (non-commercial research)",
                        "text": text,
                    }
                )
        except Exception as exc:
            logger.warning("Skipping RSS feed '%s': %s", feed_url, exc)
    logger.info("Fetched %d public news RSS snippet(s).", len(docs))
    return docs


def build_index(
    fetch_wikipedia: bool = False,
    fetch_news: bool = False,
    max_wiki_topics: int = 20,
    max_ag_news: int = 500,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Run full cleaning, deduplication, chunking, embedding, and FAISS persistence pipeline."""
    cfg = load_config()
    paths = ensure_directories(cfg)

    raw_docs: list[dict[str, Any]] = []
    raw_docs.extend(load_admin_txt_documents(paths["references_dir"]))
    raw_docs.extend(load_ag_news_csv(paths["raw_dir"], max_rows=max_ag_news))

    if fetch_wikipedia:
        raw_docs.extend(fetch_wikipedia_articles(DEFAULT_WIKI_TOPICS[:max_wiki_topics], cfg=cfg))

    if fetch_news:
        raw_docs.extend(fetch_public_news_rss(max_items=24))

    # Deduplicate documents by normalized content hash
    seen_hashes: set[str] = set()
    unique_docs: list[dict[str, Any]] = []
    duplicates_skipped = 0

    for doc in raw_docs:
        h = compute_content_hash(doc["text"])
        if h in seen_hashes:
            duplicates_skipped += 1
            continue
        seen_hashes.add(h)
        doc["content_hash"] = h
        unique_docs.append(doc)

    if not unique_docs:
        raise RuntimeError(
            "No reference documents found to index. Add .txt files to data/references/ "
            "or run with --fetch-wikipedia."
        )

    # Chunk every unique document
    all_passages: list[IndexedPassage] = []
    db_doc_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    for doc in unique_docs:
        chunks = chunk_text(doc["text"], doc_id=doc["doc_id"], cfg=cfg)
        if not chunks:
            continue
        for ch in chunks:
            all_passages.append(
                IndexedPassage(
                    chunk_id=ch.chunk_id,
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    text=ch.text,
                    url=doc.get("url"),
                    source_type=doc["source_type"],
                    source_credibility=doc["source_credibility"],
                    license=doc["license"],
                    scope="shared",
                    content_hash=doc["content_hash"],
                )
            )
        st = doc["source_type"]
        source_counts[st] = source_counts.get(st, 0) + 1
        db_doc_rows.append(
            {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "url": doc.get("url"),
                "source_type": st,
                "source_credibility": doc["source_credibility"],
                "license": doc["license"],
                "content_hash": doc["content_hash"],
                "word_count": len(tokenize_words(doc["text"])),
                "chunk_count": len(chunks),
            }
        )

    logger.info(
        "Prepared %d passages from %d unique documents (%d duplicates removed).",
        len(all_passages),
        len(db_doc_rows),
        duplicates_skipped,
    )

    # Encode in memory-bounded batches so indexing scales cleanly toward 20k-50k passages
    embedder = get_default_embedder(cfg)
    faiss_index = FaissSemanticIndex()

    total = len(all_passages)
    for start in range(0, total, batch_size):
        batch = all_passages[start : start + batch_size]
        vecs = embedder.encode([p.text for p in batch], batch_size=min(batch_size, 32))
        faiss_index.add(vecs, batch)
        logger.info("Indexed %d / %d passages", min(start + batch_size, total), total)

    built_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "dataset_version": f"local-v1-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        "built_at": built_at,
        "embedding_model": cfg["semantic_matching"]["model_name"],
        "total_documents": len(db_doc_rows),
        "total_passages": len(all_passages),
        "duplicates_skipped": duplicates_skipped,
        "sources_summary": [
            {"source_type": st, "document_count": count} for st, count in sorted(source_counts.items())
        ],
        "chunking": cfg["chunking"],
        "licensing_note": (
            "Includes only administrator-approved local references, optional AG News rows, "
            "public RSS headlines/descriptions, and CC BY-SA 4.0 Wikipedia extracts. "
            "Does NOT scan the entire internet."
        ),
    }

    index_dir = resolve_path(cfg["paths"]["index_dir"])
    faiss_index.save(index_dir, manifest=manifest)

    # Sync shared document registry into SQLite
    db = CopyShieldDB()
    db.replace_shared_manifest_docs(db_doc_rows)

    logger.info("Build complete! Manifest written to %s", index_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CopyShield AI local FAISS reference index.")
    parser.add_argument("--fetch-wikipedia", action="store_true", help="Fetch public Wikipedia sample extracts (CC BY-SA 4.0).")
    parser.add_argument("--fetch-news", action="store_true", help="Fetch permitted public news RSS headline snippets.")
    parser.add_argument("--max-wiki-topics", type=int, default=20, help="Maximum Wikipedia topics to fetch.")
    parser.add_argument("--max-ag-news", type=int, default=500, help="Maximum rows to read from data/raw/ag_news.csv.")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size (lower for less RAM).")
    args = parser.parse_args()

    manifest = build_index(
        fetch_wikipedia=args.fetch_wikipedia,
        fetch_news=args.fetch_news,
        max_wiki_topics=args.max_wiki_topics,
        max_ag_news=args.max_ag_news,
        batch_size=args.batch_size,
    )
    print(f"Indexed {manifest['total_passages']} passages across {manifest['total_documents']} documents.")


if __name__ == "__main__":
    main()
