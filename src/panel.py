"""Stage 3 — Panel construction: score_i,t → centroid_t → D_i,t → ΔD_i,t.

Builds the analysis panel from the filing scores:
- leader tier = top LEADER_TIER_SIZE banks by total assets in LEADER_RANK_FY,
  held fixed across the window (per-year re-ranking kept as robustness column)
- centroid_t   = mean leader score in year t
- D_i,t        = |score_i,t − centroid_t|   (the object of study)
- ΔD_i,t       = D_i,t − D_i,t−1
- D_full_i,t   = cosine distance between the filing's mean embedding and the
                 leader-tier mean embedding (axis-free robustness measure)
- controls: log total assets, log filing length (chars)
- dummies: covid (FY2020), y2021, y2022 (resettlement window, H3)

SIVB (group "failed_2023") is carried through the panel but excluded from the
main sample in the analysis stage — it exists only for the survivorship
robustness check.

Output: data/processed/filing_panel.parquet
"""

import numpy as np
import polars as pl

from src.config import (
    ASSETS_PATH,
    CLEAN_CORPUS_PATH,
    COMMERCIAL_TIER_SWAP,
    FILING_PANEL_PATH,
    FILING_SCORES_PATH,
    FILING_VECTORS_PATH,
    LEADER_RANK_FY,
    LEADER_TIER_SIZE,
    SHOCK_YEAR,
)


def leader_tier(assets: pl.DataFrame) -> list[str]:
    """Top banks by total assets in the (pre-shock) ranking year, fixed tier."""
    return (
        assets.filter(pl.col("group") == "kbw", pl.col("fiscal_year") == LEADER_RANK_FY)
        .sort("total_assets", descending=True)
        .head(LEADER_TIER_SIZE)["ticker"]
        .to_list()
    )


def yearly_leader_tiers(assets: pl.DataFrame) -> dict[int, list[str]]:
    """Per-year re-ranked tier (robustness against a stale fixed tier)."""
    return {
        year: grp.sort("total_assets", descending=True).head(LEADER_TIER_SIZE)["ticker"].to_list()
        for (year,), grp in assets.filter(pl.col("group") == "kbw").group_by(["fiscal_year"])
    }


def axis_distance(
    scores: pl.DataFrame, leaders: list[str], out: str, agg: str = "mean"
) -> pl.DataFrame:
    """D = |score − centroid_t| with centroid_t the leader score per year.

    `agg` picks how the leader scores are pooled into the centroid, "mean" for
    the main measure and "median" for the alternative centroid of Table A5.
    """
    pooled = pl.col("score_mean")
    centroids = (
        scores.filter(pl.col("ticker").is_in(leaders))
        .group_by("fiscal_year")
        .agg(centroid=pooled.median() if agg == "median" else pooled.mean())
    )
    return (
        scores.join(centroids, on="fiscal_year")
        .with_columns((pl.col("score_mean") - pl.col("centroid")).abs().alias(out))
        .drop("centroid")
    )


def full_space_distance(vectors: pl.DataFrame, leaders: list[str]) -> pl.DataFrame:
    """Cosine distance of each filing vector to the leader-tier mean vector."""
    vecs = {
        (r["ticker"], r["fiscal_year"]): np.array(r["vector"])
        for r in vectors.iter_rows(named=True)
    }
    centroids: dict[int, np.ndarray] = {}
    for year in vectors["fiscal_year"].unique():
        m = np.mean([vecs[(t, year)] for t in leaders if (t, year) in vecs], axis=0)
        centroids[year] = m / np.linalg.norm(m)
    rows = [
        {"ticker": t, "fiscal_year": y, "d_full": 1.0 - float(v @ centroids[y])}
        for (t, y), v in vecs.items()
    ]
    return pl.DataFrame(rows)


def build_panel() -> pl.DataFrame:
    scores = pl.read_parquet(FILING_SCORES_PATH)
    vectors = pl.read_parquet(FILING_VECTORS_PATH)
    assets = pl.read_parquet(ASSETS_PATH)
    corpus = pl.read_parquet(CLEAN_CORPUS_PATH)

    leaders = leader_tier(assets)

    panel = axis_distance(scores, leaders, out="d")

    # Robustness: per-year re-ranked tier
    year_tiers = yearly_leader_tiers(assets)
    centroids_yr = pl.concat([
        scores.filter(pl.col("fiscal_year") == y, pl.col("ticker").is_in(tier))
        .group_by("fiscal_year")
        .agg(centroid_yr=pl.col("score_mean").mean())
        for y, tier in year_tiers.items()
    ])
    panel = (
        panel.join(centroids_yr, on="fiscal_year")
        .with_columns(d_yeartier=(pl.col("score_mean") - pl.col("centroid_yr")).abs())
        .drop("centroid_yr")
    )

    # Robustness: alternative leader centroids (appendix Table A5)
    commercial = [COMMERCIAL_TIER_SWAP.get(t, t) for t in leaders]
    panel = panel.join(
        axis_distance(scores, commercial, out="d_comm").select("ticker", "fiscal_year", "d_comm"),
        on=["ticker", "fiscal_year"],
    ).join(
        axis_distance(scores, leaders, out="d_median", agg="median")
        .select("ticker", "fiscal_year", "d_median"),
        on=["ticker", "fiscal_year"],
    )

    panel = (
        panel.join(full_space_distance(vectors, leaders), on=["ticker", "fiscal_year"])
        .join(assets.select("ticker", "fiscal_year", "total_assets"), on=["ticker", "fiscal_year"])
        .join(corpus.select("ticker", "fiscal_year", "char_count"), on=["ticker", "fiscal_year"])
        .with_columns(
            is_leader=pl.col("ticker").is_in(leaders),
            log_assets=pl.col("total_assets").log(),
            log_length=pl.col("char_count").log(),
            covid=(pl.col("fiscal_year") == SHOCK_YEAR).cast(pl.Int8),
            y2021=(pl.col("fiscal_year") == 2021).cast(pl.Int8),
            y2022=(pl.col("fiscal_year") == 2022).cast(pl.Int8),
        )
        .sort("ticker", "fiscal_year")
        .with_columns(
            d_lag=pl.col("d").shift(1).over("ticker"),
            d_full_lag=pl.col("d_full").shift(1).over("ticker"),
            d_yeartier_lag=pl.col("d_yeartier").shift(1).over("ticker"),
            d_comm_lag=pl.col("d_comm").shift(1).over("ticker"),
            d_median_lag=pl.col("d_median").shift(1).over("ticker"),
        )
        .with_columns(
            dd=pl.col("d") - pl.col("d_lag"),
            dd_full=pl.col("d_full") - pl.col("d_full_lag"),
            dd_yeartier=pl.col("d_yeartier") - pl.col("d_yeartier_lag"),
            dd_comm=pl.col("d_comm") - pl.col("d_comm_lag"),
            dd_median=pl.col("d_median") - pl.col("d_median_lag"),
        )
    )
    return panel


def run_panel() -> None:
    panel = build_panel()
    panel.write_parquet(FILING_PANEL_PATH)
    leaders = panel.filter(pl.col("is_leader"))["ticker"].unique().to_list()
    followers = panel.filter(~pl.col("is_leader"), pl.col("group") == "kbw")
    print(f"Leader tier (FY{LEADER_RANK_FY} assets): {sorted(leaders)}")
    print(f"Panel: {panel.height} rows, "
          f"{followers.filter(pl.col('dd').is_not_null()).height} follower ΔD observations")
