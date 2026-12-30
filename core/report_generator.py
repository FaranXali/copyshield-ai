"""ReportLab PDF report generator matching CopyShield AI's minimalist branding."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Quiet-Sage brand palette matching the web interface
NAVY = colors.HexColor("#1A2E2E")       # Deep pine charcoal ink
ACCENT = colors.HexColor("#EA665B")     # Warm coral signature accent
LINK_CORAL = colors.HexColor("#C24E44") # Accessible coral for URLs on cream/white
SLATE = colors.HexColor("#2C4342")      # Pine-slate body text
MUTED = colors.HexColor("#5D7774")      # Muted sage metadata
BORDER = colors.HexColor("#B3C8C5")     # Soft sage hairline
SUBTLE_BG = colors.HexColor("#E8F0ED")  # Misty sage tint
CARD_BG = colors.HexColor("#F4F7F3")    # Cloud-cream card background

BAND_COLORS = {
    "low": (colors.HexColor("#266448"), colors.HexColor("#E2F0E8")),
    "medium": (colors.HexColor("#9A5F12"), colors.HexColor("#FBF0D8")),
    "high": (colors.HexColor("#B43C33"), colors.HexColor("#FAE6E3")),
}


def _format_timestamp(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return iso_str


def _safe_text(value: Any) -> str:
    return xml_escape(str(value or ""))


def generate_pdf_report(
    report: dict[str, Any],
    include_full_text: bool = False,
    full_submitted_text: str | None = None,
) -> bytes:
    """Render an explainable, brand-aligned CopyShield AI PDF report into bytes."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="CopyShield AI — Similarity Risk Report",
        author="CopyShield AI",
    )

    styles = getSampleStyleSheet()
    s_brand = ParagraphStyle(
        "Brand", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=15, textColor=NAVY
    )
    s_meta = ParagraphStyle(
        "Meta", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, textColor=MUTED
    )
    s_h2 = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=5,
    )
    s_body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=SLATE,
    )
    s_excerpt = ParagraphStyle(
        "Excerpt",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=11.5,
        textColor=NAVY,
    )
    s_small = ParagraphStyle(
        "Small",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        textColor=MUTED,
    )

    story: list[Any] = []

    # Header bar
    header_table = Table(
        [
            [
                Paragraph('CopyShield <font color="#EA665B">AI</font>', s_brand),
                Paragraph(
                    f"Similarity Screening Report<br/>"
                    f"Generated: {_safe_text(_format_timestamp(report.get('created_at', '')))}",
                    ParagraphStyle("RightMeta", parent=s_meta, alignment=2),
                ),
            ]
        ],
        colWidths=[90 * mm, 84 * mm],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 3 * mm))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER))
    story.append(Spacer(1, 4 * mm))

    # Disclaimer callout
    disclaimer = report.get(
        "disclaimer",
        "CopyShield AI estimates content similarity risk. Similarity is not proof of copyright infringement. This tool does not provide legal advice.",
    )
    disc_tbl = Table([[Paragraph(f"<b>Notice:</b> {_safe_text(disclaimer)}", s_small)]], colWidths=[174 * mm])
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), CARD_BG),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, ACCENT),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(disc_tbl)
    story.append(Spacer(1, 5 * mm))

    # Summary KPI table
    cat_key = str(report.get("risk_category_key", "low"))
    fg_col, bg_col = BAND_COLORS.get(cat_key, BAND_COLORS["low"])
    doc_label = _safe_text(report.get("document_label", "Submitted text"))
    chunk_count = int(report.get("chunk_count", 0))
    chunk_word = "chunk" if chunk_count == 1 else "chunks"
    story.append(Paragraph(f"Document: <b>{doc_label}</b> &nbsp;&middot;&nbsp; "
                           f"{int(report.get('word_count', 0))} words &nbsp;&middot;&nbsp; "
                           f"{chunk_count} {chunk_word} &nbsp;&middot;&nbsp; "
                           f"{float(report.get('processing_time_ms', 0)):.0f} ms", s_body))
    story.append(Spacer(1, 3 * mm))

    weights = report.get("weights", {"semantic_weight": 0.6, "exact_weight": 0.4})
    kpi_table = Table(
        [
            [
                Paragraph("OVERALL RISK SCORE", s_small),
                Paragraph("CATEGORY", s_small),
                Paragraph(f"SEMANTIC ({int(weights['semantic_weight'] * 100)}%)", s_small),
                Paragraph(f"EXACT MATCH ({int(weights['exact_weight'] * 100)}%)", s_small),
            ],
            [
                Paragraph(
                    f"<b><font size='16'>{float(report.get('overall_score', 0)):.1f}</font> / 100</b>",
                    ParagraphStyle("KpiVal", parent=s_body, textColor=NAVY),
                ),
                Paragraph(
                    f"<b><font color='{fg_col.hexval()}'>{_safe_text(report.get('risk_category', 'Low Risk'))}</font></b>",
                    ParagraphStyle("KpiCat", parent=s_body, textColor=fg_col),
                ),
                Paragraph(f"<b>{float(report.get('semantic_score', 0)):.1f} / 100</b>", s_excerpt),
                Paragraph(f"<b>{float(report.get('exact_score', 0)):.1f} / 100</b>", s_excerpt),
            ],
        ],
        colWidths=[48 * mm, 42 * mm, 42 * mm, 42 * mm],
    )
    kpi_table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("BACKGROUND", (1, 0), (1, -1), bg_col),
                ("BACKGROUND", (0, 0), (0, 0), SUBTLE_BG),
                ("BACKGROUND", (2, 0), (3, 0), SUBTLE_BG),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(kpi_table)

    # Matching Sources
    matches = report.get("matches", [])
    story.append(Paragraph(f"Top Matching Sources ({len(matches)})", s_h2))
    if not matches:
        story.append(Paragraph("No matching reference passages were retrieved from the indexed library.", s_body))
    else:
        for m in matches:
            src_url = m.get("source_url")
            url_line = f"<br/><font color='{LINK_CORAL.hexval()}'>{_safe_text(src_url)}</font>" if src_url else ""
            meta_line = (
                f"#{int(m.get('rank', 0))} &nbsp;<b>{_safe_text(m.get('source_title', 'Unknown'))}</b>"
                f"{url_line}<br/>"
                f"Risk: <b>{float(m.get('overall_score', 0)):.1f}</b> ({_safe_text(m.get('risk_category', ''))}) "
                f"&nbsp;|&nbsp; Semantic: {float(m.get('semantic_score', 0)):.1f} "
                f"&nbsp;|&nbsp; Exact: {float(m.get('exact_score', 0)):.1f} "
                f"&nbsp;|&nbsp; Credibility: {_safe_text(m.get('source_credibility', 'Reference'))}"
            )
            sub_excerpt = _safe_text(str(m.get("submitted_passage", ""))[:700])
            ref_excerpt = _safe_text(str(m.get("reference_passage", ""))[:700])
            explanation = _safe_text(m.get("explanation", ""))

            phrases = m.get("matched_phrases") or []
            phrase_str = ""
            if phrases:
                top_p = ", ".join(f'"{_safe_text(p.get("phrase", "")[:90])}"' for p in phrases[:3])
                phrase_str = f"<br/><b>Matched phrase(s):</b> {top_p}"

            card = Table(
                [
                    [Paragraph(meta_line, s_excerpt), ""],
                    [
                        Paragraph(f"<b>Submitted excerpt:</b><br/>{sub_excerpt}", s_small),
                        Paragraph(f"<b>Reference excerpt:</b><br/>{ref_excerpt}", s_small),
                    ],
                    [Paragraph(f"<b>Explanation:</b> {explanation}{phrase_str}", s_small), ""],
                ],
                colWidths=[87 * mm, 87 * mm],
            )
            card.setStyle(
                TableStyle(
                    [
                        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                        ("LINEBELOW", (0, 0), (-1, 0), 0.5, BORDER),
                        ("LINEBELOW", (0, 1), (-1, 1), 0.5, BORDER),
                        ("LINEBEFORE", (1, 1), (1, 1), 0.5, BORDER),
                        ("SPAN", (0, 0), (1, 0)),
                        ("SPAN", (0, 2), (1, 2)),
                        ("BACKGROUND", (0, 0), (1, 0), SUBTLE_BG),
                        ("BACKGROUND", (0, 1), (1, 2), CARD_BG),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            story.append(card)
            story.append(Spacer(1, 3.5 * mm))

    # Suggested Next Steps
    steps = report.get("manual_review_steps", [])
    if steps:
        story.append(Paragraph("Suggested Next Steps for Manual Review", s_h2))
        for step in steps:
            story.append(Paragraph(f"&bull;&nbsp; {_safe_text(step)}", s_body))

    # Model & Dataset Provenance
    story.append(Paragraph("Model &amp; Reference Dataset Information", s_h2))
    model_info = report.get("model_info", {})
    ref_stats = report.get("reference_stats", {})
    prov_rows = [
        ["Embedding Model", f"{model_info.get('embedding_model', 'all-MiniLM-L6-v2')} (local CPU)"],
        ["Exact Matching", f"Shingles {model_info.get('shingle_sizes', [3, 5, 8])}, Jaccard + Containment, LCS"],
        ["Chunking Strategy", f"{model_info.get('chunking', {}).get('sentences_per_chunk', 3)} sentences, "
                              f"{model_info.get('chunking', {}).get('sentence_overlap', 1)} overlap"],
        ["Shared Index Passages", str(ref_stats.get("shared_passages_indexed", 0))],
        ["Private Ref Passages", str(ref_stats.get("private_passages_searched", 0))],
        ["Dataset Version", str(ref_stats.get("dataset_version", "unindexed"))],
        ["Analysis ID", str(report.get("analysis_id", ""))],
    ]
    prov_table = Table(
        [[Paragraph(f"<b>{_safe_text(k)}</b>", s_small), Paragraph(_safe_text(v), s_small)] for k, v in prov_rows],
        colWidths=[52 * mm, 122 * mm],
    )
    prov_table.setStyle(
        TableStyle(
            [
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(prov_table)

    # Limitations
    story.append(Paragraph("Limitations", s_h2))
    story.append(
        Paragraph(
            "CopyShield AI screens content only against its indexed local reference library "
            "(plus any optional private references or public search-result snippets explicitly enabled). "
            "It does not scan the entire internet, does not perform OCR on scanned PDFs in version 1, "
            "and its 0–30 / 31–65 / 66–100 bands are preliminary research thresholds rather than legally "
            "validated infringement probabilities.",
            s_small,
        )
    )

    # Optional full submitted text (EXCLUDED by default for privacy)
    if include_full_text and full_submitted_text:
        story.append(Paragraph("Included Submitted Text (User Opt-In)", s_h2))
        for para in full_submitted_text.split("\n\n"):
            cleaned = para.strip()
            if cleaned:
                story.append(Paragraph(_safe_text(cleaned), s_small))
                story.append(Spacer(1, 2 * mm))

    doc.build(story)
    return buf.getvalue()
