"""Stage 2 — Embedding + axis projection ("risk extraction").

Embeds each chunk with a sentence-transformer, builds the bipolar
"risk salience" axis from the LM-grounded anchor words (SemAxis),
projects every chunk onto it, and aggregates chunk scores to one row
per filing (company-year). Filing score = mean chunk score (projection
of the mean embedding = mean of chunk projections).

Outputs:
- data/processed/corpus_clean.parquet    cleaned corpus (one row per filing)
- data/processed/chunk_scores.parquet    chunk-level scores (for face validity)
- data/processed/filing_scores.parquet   filing-level scores + semantic drift
- data/processed/filing_vectors.parquet  filing-level mean embeddings (for the
                                         full-embedding-space distance in stage 3)
"""

import numpy as np
import polars as pl
from sentence_transformers import SentenceTransformer

from src.config import (
    ANCHORS_HIGH,
    ANCHORS_LOW,
    CHUNK_SCORES_PATH,
    CLEAN_CORPUS_PATH,
    CORPUS_PATH,
    EMBEDDING_MODEL,
    FILING_SCORES_PATH,
    FILING_VECTORS_PATH,
)
from src.preprocessing import chunk_corpus, clean_corpus


def build_axis(model: SentenceTransformer) -> np.ndarray:
    """One unit vector pointing from the calm pole toward the alarmed pole."""
    pole_high = model.encode(ANCHORS_HIGH, normalize_embeddings=True).mean(axis=0)
    pole_low = model.encode(ANCHORS_LOW, normalize_embeddings=True).mean(axis=0)
    axis = pole_high - pole_low
    return axis / np.linalg.norm(axis)


def score_chunks(chunks: pl.DataFrame, model: SentenceTransformer) -> tuple[pl.DataFrame, np.ndarray]:
    """Embed all chunks and project them onto the axis.

    Returns the chunk frame with a `score` column, plus the (n_chunks, dim)
    embedding matrix for downstream aggregation.
    """
    axis = build_axis(model)
    vecs = model.encode(
        chunks["chunk_text"].to_list(),
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=True,
    )
    scores = vecs @ axis  # scalar projection: one number per chunk
    return chunks.with_columns(score=pl.Series(scores)), vecs


def aggregate_filings(
    chunks: pl.DataFrame, vecs: np.ndarray
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Chunk scores -> one row per filing, plus year-over-year semantic drift.

    Returns (filing_scores, filing_vectors); the filing vector is the
    renormalized mean chunk embedding, kept for the full-embedding-space
    distance robustness in stage 3.
    """
    filings = (
        chunks.group_by("ticker", "group", "fiscal_year")
        .agg(
            n_chunks=pl.len(),
            score_mean=pl.col("score").mean(),
            score_std=pl.col("score").std(),
        )
        .sort("ticker", "fiscal_year")
    )

    keys = chunks.select("ticker", "fiscal_year").with_row_index("idx")
    filing_vecs: dict[tuple[str, int], np.ndarray] = {}
    for (ticker, year), grp in keys.group_by(["ticker", "fiscal_year"]):
        v = vecs[grp["idx"].to_numpy()].mean(axis=0)
        filing_vecs[(ticker, year)] = v / np.linalg.norm(v)

    # drift = 1 - cosine similarity to the same firm's previous-year filing
    drifts = []
    for r in filings.iter_rows(named=True):
        prev = filing_vecs.get((r["ticker"], r["fiscal_year"] - 1))
        cur = filing_vecs[(r["ticker"], r["fiscal_year"])]
        drifts.append(1.0 - float(prev @ cur) if prev is not None else None)
    filings = filings.with_columns(drift=pl.Series(drifts, dtype=pl.Float64))

    vectors = pl.DataFrame({
        "ticker": [k[0] for k in filing_vecs],
        "fiscal_year": [k[1] for k in filing_vecs],
        "vector": [v.tolist() for v in filing_vecs.values()],
    }).sort("ticker", "fiscal_year")

    return filings, vectors


def run_embeddings() -> None:
    corpus = clean_corpus(pl.read_parquet(CORPUS_PATH))
    CLEAN_CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    corpus.write_parquet(CLEAN_CORPUS_PATH)
    print(f"Cleaned corpus: {corpus.height} filings, {corpus['ticker'].n_unique()} companies")

    chunks = chunk_corpus(corpus)
    print(f"Chunked into {chunks.height} chunks "
          f"(median {chunks['n_words'].median():.0f} words)")

    model = SentenceTransformer(EMBEDDING_MODEL)
    chunks, vecs = score_chunks(chunks, model)
    chunks.write_parquet(CHUNK_SCORES_PATH)

    filings, vectors = aggregate_filings(chunks, vecs)
    filings.write_parquet(FILING_SCORES_PATH)
    vectors.write_parquet(FILING_VECTORS_PATH)
    print(f"Saved {filings.height} filing scores to {FILING_SCORES_PATH}")
