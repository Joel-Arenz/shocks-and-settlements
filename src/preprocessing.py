"""Corpus cleaning and chunking (feeds stage 2).

Applies the data-quality decisions from notebooks/02_exploration.ipynb
(drop broken extractions, strip header boilerplate and HTML remnants) and
splits each filing into embedding-sized chunks.
"""

import re

import polars as pl

from src.config import (
    BROKEN_TICKERS,
    CHUNK_MAX_WORDS,
    CHUNK_MIN_WORDS,
    MIN_CHAR_COUNT,
)

# "Part I ... Item 1A. Risk Factors." header at the very start of the section
_HEADER_RE = re.compile(
    r"^\s*(part\s+i\b[\s\.]*)?item\s+1a\.?[\s\.]*risk\s+factors[\s\.]*",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]{1,300}>")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;:])\s+")

_HTML_ENTITIES = {
    "&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">",
    "&#8217;": "'", "&#8220;": '"', "&#8221;": '"', "&#8211;": "-",
}


def clean_text(text: str) -> str:
    """Strip the section header, HTML remnants, and excess whitespace."""
    text = _HEADER_RE.sub("", text)
    text = _HTML_TAG_RE.sub(" ", text)
    for entity, repl in _HTML_ENTITIES.items():
        text = text.replace(entity, repl)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def clean_corpus(df: pl.DataFrame) -> pl.DataFrame:
    """Drop unusable filings, clean the text, recompute char_count."""
    return (
        df.filter(
            ~pl.col("ticker").is_in(BROKEN_TICKERS),
            pl.col("char_count") >= MIN_CHAR_COUNT,
        )
        .with_columns(
            pl.col("filing_date").str.to_date("%Y-%m-%d"),
            pl.col("report_date").str.to_date("%Y-%m-%d"),
            pl.col("item_1a_text")
            .map_elements(clean_text, return_dtype=pl.String)
            .alias("item_1a_text"),
        )
        .with_columns(char_count=pl.col("item_1a_text").str.len_chars())
        .sort("ticker", "fiscal_year")
    )


def _split_long_line(line: str, max_words: int) -> list[str]:
    """Split a single over-long paragraph at sentence boundaries."""
    parts, buf, n = [], [], 0
    for sent in _SENTENCE_SPLIT_RE.split(line):
        w = len(sent.split())
        if buf and n + w > max_words:
            parts.append(" ".join(buf))
            buf, n = [], 0
        buf.append(sent)
        n += w
    if buf:
        parts.append(" ".join(buf))
    return parts


def chunk_text(
    text: str,
    max_words: int = CHUNK_MAX_WORDS,
    min_words: int = CHUNK_MIN_WORDS,
) -> list[str]:
    """Pack the filing's lines (paragraphs/headings) into chunks of
    min_words..max_words, so each chunk fits the encoder's token limit."""
    pieces: list[str] = []
    for line in text.split("\n"):
        if len(line.split()) > max_words:
            pieces.extend(_split_long_line(line, max_words))
        else:
            pieces.append(line)

    chunks, buf, n = [], [], 0
    for piece in pieces:
        w = len(piece.split())
        if buf and n + w > max_words:
            chunks.append(" ".join(buf))
            buf, n = [], 0
        buf.append(piece)
        n += w
    if buf:
        # a too-short tail is merged backwards rather than kept as noise
        if n < min_words and chunks:
            chunks[-1] += " " + " ".join(buf)
        else:
            chunks.append(" ".join(buf))
    return chunks


def chunk_corpus(df: pl.DataFrame) -> pl.DataFrame:
    """Explode the corpus into one row per chunk (long format)."""
    rows = []
    for r in df.iter_rows(named=True):
        for i, chunk in enumerate(chunk_text(r["item_1a_text"])):
            rows.append({
                "ticker": r["ticker"],
                "group": r["group"],
                "fiscal_year": r["fiscal_year"],
                "chunk_id": i,
                "chunk_text": chunk,
                "n_words": len(chunk.split()),
            })
    return pl.DataFrame(rows)
