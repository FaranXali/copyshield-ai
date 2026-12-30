"""Unit tests for text extraction, preprocessing, and overlapping chunking."""

from io import BytesIO

from docx import Document
from reportlab.pdfgen import canvas
import pytest

from core.chunker import chunk_text
from core.text_extractor import (
    ExtractionError,
    extract_from_paste,
    extract_from_upload,
    validate_upload_metadata,
)
from core.text_preprocessor import (
    compute_content_hash,
    normalize_whitespace,
    split_sentences,
    tokenize_words,
)


def _make_selectable_pdf(text: str) -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 720, text)
    c.showPage()
    c.save()
    return buf.getvalue()


def _make_blank_pdf() -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf)
    c.showPage()
    c.save()
    return buf.getvalue()


def _make_docx(paragraphs: list[str]) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_paste_extraction_validates_and_normalizes():
    result = extract_from_paste("  Copyright law   protects original expression,\r\nnot underlying ideas.  ")
    assert result.source_type == "paste"
    assert "Copyright law protects original expression" in result.text
    assert result.word_count >= 7


def test_paste_extraction_rejects_short_text():
    with pytest.raises(ExtractionError, match="at least"):
        extract_from_paste("Too short")


def test_txt_upload_extraction():
    content = b"Original literary works are protected under copyright law in many jurisdictions."
    result = extract_from_upload("draft.txt", content)
    assert result.source_type == "txt"
    assert result.filename == "draft.txt"
    assert "literary works" in result.text


def test_docx_upload_extraction():
    data = _make_docx([
        "First paragraph explaining intellectual property rights and academic ethics.",
        "Second paragraph covering fair dealing exceptions under Section 52.",
    ])
    result = extract_from_upload("paper.docx", data)
    assert result.source_type == "docx"
    assert "Section 52" in result.text


def test_selectable_pdf_extraction():
    pdf_bytes = _make_selectable_pdf(
        "CopyShield AI screens documents locally for textual and semantic similarity risk."
    )
    result = extract_from_upload("report.pdf", pdf_bytes)
    assert result.source_type == "pdf"
    assert result.page_count == 1
    assert "CopyShield AI" in result.text


def test_non_selectable_pdf_raises_clear_error():
    blank_pdf = _make_blank_pdf()
    with pytest.raises(ExtractionError, match="no selectable text"):
        extract_from_upload("scan.pdf", blank_pdf)


def test_upload_rejects_invalid_extension_and_oversized_file():
    with pytest.raises(ExtractionError, match="Unsupported file type"):
        validate_upload_metadata("image.png", 1024)

    with pytest.raises(ExtractionError, match="maximum allowed size"):
        validate_upload_metadata("huge.txt", 15 * 1024 * 1024)


def test_whitespace_normalization_and_hyphen_join():
    raw = "intel-\nlectual   property\r\n\r\n\r\nrights\u00ad."
    assert normalize_whitespace(raw) == "intellectual property\n\nrights."


def test_sentence_splitter_handles_abbreviations_and_offsets():
    text = (
        "Dr. Rao studied Section 52, e.g. research use, in India. "
        "His work cited Fig. 2 carefully. "
        "The findings remained preliminary."
    )
    spans = split_sentences(text)
    assert len(spans) == 3
    for span in spans:
        assert text[span.start_char:span.end_char] == span.text


def test_content_hash_is_deterministic_across_whitespace():
    h1 = compute_content_hash("Original   Text Here!")
    h2 = compute_content_hash("original text here")
    assert h1 == h2


def test_chunker_creates_overlapping_three_sentence_chunks():
    text = (
        "Sentence one introduces copyright screening tools. "
        "Sentence two explains exact shingle matching methods. "
        "Sentence three introduces dense semantic embeddings. "
        "Sentence four discusses FAISS vector search efficiency. "
        "Sentence five concludes with explainable risk reporting."
    )
    chunks = chunk_text(text, doc_id="sample", sentences_per_chunk=3, sentence_overlap=1)
    assert len(chunks) == 2
    assert "Sentence one" in chunks[0].text
    assert "Sentence three" in chunks[0].text
    assert "Sentence three" in chunks[1].text
    assert "Sentence five" in chunks[1].text
    for c in chunks:
        assert text[c.start_char:c.end_char] == c.text


def test_chunker_handles_short_single_sentence_text():
    text = "Copyright protects expression rather than general ideas or facts."
    chunks = chunk_text(text, doc_id="short")
    assert len(chunks) == 1
    assert chunks[0].sentence_count == 1
    assert tokenize_words(chunks[0].text)[0] == "copyright"
