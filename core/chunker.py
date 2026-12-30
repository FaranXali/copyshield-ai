"""Overlapping sentence-based document chunker for CopyShield AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.config import load_config
from core.text_preprocessor import split_sentences, tokenize_words


@dataclass(frozen=True)
class TextChunk:
    """Overlapping chunk of text preserving exact character offsets."""

    chunk_id: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    sentence_count: int
    word_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "sentence_count": self.sentence_count,
            "word_count": self.word_count,
        }


def chunk_text(
    text: str,
    doc_id: str = "doc",
    sentences_per_chunk: int | None = None,
    sentence_overlap: int | None = None,
    min_chunk_words: int | None = None,
    cfg: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """Split text into overlapping sentence chunks (default: 3 sentences, 1 overlap).

    Character offsets always point back into the exact normalized `text` input
    so downstream highlighting aligns accurately.
    """
    config = cfg or load_config()
    chunk_cfg = config.get("chunking", {})

    size = int(sentences_per_chunk if sentences_per_chunk is not None else chunk_cfg.get("sentences_per_chunk", 3))
    overlap = int(sentence_overlap if sentence_overlap is not None else chunk_cfg.get("sentence_overlap", 1))
    min_words = int(min_chunk_words if min_chunk_words is not None else chunk_cfg.get("min_chunk_words", 5))

    if size < 1:
        raise ValueError("sentences_per_chunk must be >= 1")
    if overlap < 0 or overlap >= size:
        raise ValueError("sentence_overlap must satisfy 0 <= overlap < sentences_per_chunk")

    if not text or not text.strip():
        return []

    sentences = split_sentences(text)
    if not sentences:
        return []

    step = size - overlap
    chunks: list[TextChunk] = []

    if len(sentences) <= size:
        start_char = sentences[0].start_char
        end_char = sentences[-1].end_char
        chunk_body = text[start_char:end_char].strip()
        wc = len(tokenize_words(chunk_body))
        if wc > 0:
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}::0",
                    chunk_index=0,
                    text=chunk_body,
                    start_char=start_char,
                    end_char=end_char,
                    sentence_count=len(sentences),
                    word_count=wc,
                )
            )
        return chunks

    idx = 0
    while idx < len(sentences):
        window = sentences[idx : idx + size]
        start_char = window[0].start_char
        end_char = window[-1].end_char
        chunk_body = text[start_char:end_char].strip()
        wc = len(tokenize_words(chunk_body))

        # Keep chunk if it meets minimum word count (or if it's the only/final useful fragment)
        if wc >= min_words or not chunks:
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}::{len(chunks)}",
                    chunk_index=len(chunks),
                    text=chunk_body,
                    start_char=start_char,
                    end_char=end_char,
                    sentence_count=len(window),
                    word_count=wc,
                )
            )

        if idx + size >= len(sentences):
            break
        idx += step

    return chunks
