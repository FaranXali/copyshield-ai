# CopyShield AI

**Local Content Similarity & Copyright-Risk Screening Tool**  
Academic research project for VTU **Research Methodology & Intellectual Property Rights (IPR)**.

> **Important Disclaimer:** CopyShield AI estimates content similarity risk. Similarity is not proof of copyright infringement. This tool does not provide legal advice.

---

## Key Features

- **100% Local AI Inference:** All embeddings and similarity scoring run locally on CPU using `sentence-transformers/all-MiniLM-L6-v2` and `faiss-cpu`. Submitted documents are never sent to external AI APIs.
- **Document Input & Validation:** Paste text directly or upload `.txt`, `.docx`, or selectable-text `.pdf` files (up to 10 MB). Scanned/image-only PDFs return a clear error (OCR is excluded in version 1).
- **Hybrid Similarity Detection:**
  - **Exact Matching:** 3-, 5-, and 8-word shingles, Jaccard similarity, directional containment, and word-level longest common substring (LCS) with accurate phrase highlighting.
  - **Semantic Matching:** Overlapping 3-sentence chunks (1-sentence overlap), normalized `all-MiniLM-L6-v2` embeddings, and FAISS `IndexFlatIP` cosine retrieval (top 5 by default, up to 10).
- **Configurable Experimental Risk Scoring (`config.yaml`):**
  - `Risk Score = (0.60 × Semantic Score) + (0.40 × Exact Match Score)`
  - Preliminary research bands: `0–30` Low Risk · `31–65` Medium Risk · `66–100` High Risk
  - Source popularity is intentionally excluded. Semantic score, exact score, and source credibility are displayed separately.
- **Explainable Comparison UI:** Side-by-side submitted vs. reference passages with distinct exact-phrase vs. semantic-block highlights, plain-language flag explanations, and source URLs/provenance.
- **Privacy by Default:** Uploaded files are deleted immediately after parsing. Submitted text is not permanently stored by default. Reports are saved to SQLite **only** when you explicitly opt in, and saved reports can be permanently deleted anytime.
- **PDF Report Export:** Download brand-aligned ReportLab PDFs with scores, excerpts, explanations, manual-review steps, model/dataset info, limitations, and disclaimer. Full submitted text is omitted unless you explicitly check the opt-in box.
- **Isolated Private References:** Upload private baseline reference documents separately from the shared reference index.
- **Optional Live Discovery:** Compliant public Wikipedia MediaWiki search-snippet lookup (off by default; sends up to 7 keywords only—never the full document) clearly labeled as `Live Snippet`.
- **Legal Awareness Page:** Plain-language overview of copyright fundamentals, idea vs. expression, substantial similarity, the Indian Copyright Act 1957 (Sections 13 & 52 / fair dealing), and AI-generated content questions.

---

## Architecture Note (Web Interface)

The initial academic brief listed Streamlit for prototyping. To deliver a **minimalist, responsive, production-grade website** without dashboard clutter while keeping **100% of the requested Python ML, FAISS, SQLite, ReportLab, YAML, and pytest stack**, the app uses a lightweight **FastAPI** backend serving a bespoke HTML/CSS/vanilla JS frontend directly on one local server (`http://127.0.0.1:8000`). No Node build step or external CDN trackers are required.

---

## Project Structure

```text
.
├── app.py                     # FastAPI server & REST API
├── config.yaml                # All weights, thresholds, model & upload settings
├── requirements.txt
├── pytest.ini
├── README.md
├── core/
│   ├── config.py              # YAML loader & path resolver
│   ├── logger.py              # Rotating file + console logging
│   ├── text_extractor.py      # Paste, TXT, DOCX, selectable-text PDF extraction
│   ├── text_preprocessor.py   # Normalization, tokenization, sentence spans, hashing
│   ├── chunker.py             # Overlapping 3-sentence chunker (1-sentence overlap)
│   ├── exact_matcher.py       # 3/5/8 shingles, Jaccard, containment, LCS, phrases
│   ├── semantic_matcher.py    # all-MiniLM-L6-v2 + FAISS CPU index wrapper
│   ├── risk_calculator.py     # Configurable 60/40 hybrid score & bands
│   ├── highlighting.py        # Safe HTML highlighting & plain-language rationales
│   ├── analyzer.py            # End-to-end hybrid orchestrator
│   ├── live_discovery.py      # Optional Wikipedia public API snippet search
│   └── report_generator.py    # ReportLab PDF generator
├── database/
│   ├── db.py                  # SQLite schema & privacy-enforced CRUD
│   └── models.py              # Typed record dataclasses
├── scripts/
│   ├── build_index.py         # Build/update FAISS index + provenance manifest
│   └── evaluate.py            # Reproducible Exact vs Semantic vs Hybrid benchmark
├── static/
│   ├── index.html             # Minimalist SPA shell (6 views)
│   ├── styles.css             # Navy / electric blue / white Swiss-minimal CSS
│   └── app.js                 # Client routing, API wiring, explainable renderer
├── data/
│   ├── references/            # Admin-approved local TXT reference corpus
│   ├── raw/                   # Optional AG News CSV (data/raw/ag_news.csv)
│   ├── processed/
│   ├── index/                 # Generated FAISS index, metadata.json, manifest.json
│   └── evaluation/            # Labelled eval dataset & generated benchmark outputs
├── sample_inputs/             # Demo inputs (verbatim, paraphrased, original)
└── tests/                     # Unit & FastAPI integration tests
```

---

## Setup & Installation

### 1. Create virtual environment & install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Recommended: Python 3.11+. On Python 3.14, installing CPU PyTorch wheels with `--extra-index-url https://download.pytorch.org/whl/cpu` keeps downloads smaller.)*

### 2. Build the local reference index

To build from the included administrator-approved TXT documents in `data/references/`:

```powershell
python scripts/build_index.py
```

To also fetch permitted public English Wikipedia extracts (CC BY-SA 4.0) and public news RSS summary snippets:

```powershell
python scripts/build_index.py --fetch-wikipedia --fetch-news
```

*(Optional: place an AG News CSV at `data/raw/ag_news.csv` and rerun `scripts/build_index.py` to scale toward 20,000–50,000 passages.)*

### 3. Start the web application

```powershell
python app.py
```

Open **http://127.0.0.1:8000** in your browser. Interactive API docs are available at **http://127.0.0.1:8000/api/docs**.

---

## Testing & Research Evaluation

Run the full automated test suite:

```powershell
python -m pytest -v
```

Run the reproducible research evaluation comparing **Exact matching alone**, **Semantic matching alone**, and **Hybrid matching**:

```powershell
python scripts/evaluate.py
```

Outputs are written to `data/evaluation/eval_results.json` and `data/evaluation/eval_results.md`, and automatically displayed on the **About** page in the web UI.

---

## Known Limitations

- Screens only against the indexed local reference library (plus any optional isolated private docs or live Wikipedia search snippets). It does **not** scan the entire internet.
- Does not perform OCR on scanned image PDFs in version 1.
- Risk thresholds (`0–30`, `31–65`, `66–100`) are preliminary experimental values, not legally validated infringement probabilities.
- Built for local single-user academic demonstration. Public multi-user deployment requires authentication, authorization, HTTPS, and isolated multi-tenant storage.

## Phase 2 Roadmap (Not Yet Implemented)

A separate image-similarity module is planned after the text checker matures: perceptual hashing (pHash/dHash), CLIP image embeddings, FAISS image search, and permitted reference image collections with independent evaluation and threshold calibration.
