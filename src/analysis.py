"""Stage 4 — Panel models.

Main sample: KBW followers (leader tier and SIVB excluded), FY2018–2022
(ΔD needs the FY2017 lag). All regressions: pooled OLS with firm-clustered
SEs (~19 clusters — few; noted as caveat in the paper).

Models
- primary        ΔD = α + β1·D_lag + β2·COVID + β3·D_lag×COVID + controls
                 β1: baseline reversion (H1). β3 decisive: <0 → faster
                 convergence in 2020 (D&P, H2b); >0 → drift (F&M, H2a).
- resettlement   adds separate 2021/2022 dummies + interactions (H3).
- convergent_validity  D ~ log assets, pre-shock years only (graded field
                 structure) — a validity check on D, not a hypothesis.
- heterogeneity  D_lag×COVID×log assets — pre-planned check because H2a and
                 H2b can hold simultaneously in different follower subgroups.
- robustness     primary re-run with (a) full-embedding-space distance,
                 (b) per-year re-ranked leader tier, (c) SIVB added.
- Brown-Forsythe test on D across followers per year (dispersion corroboration).

Outputs: results/tables/regressions.csv, results/tables/dispersion.csv
"""

import re

import polars as pl
import statsmodels.formula.api as smf
from scipy import stats

from src.config import COMMERCIAL_TIER_SWAP, FILING_PANEL_PATH, RESULTS_TABLES

PRIMARY_FORMULA = "dd ~ d_lag * covid + log_assets + log_length"

FORMULAS = {
    "primary": PRIMARY_FORMULA,
    "resettlement_h3": "dd ~ d_lag * (covid + y2021 + y2022) + log_assets + log_length",
    "convergent_validity": "d ~ log_assets",
    "heterogeneity": "dd ~ d_lag * covid * log_assets + log_length",
    "robust_full_space": "dd_full ~ d_full_lag * covid + log_assets + log_length",
    "robust_full_space_h3": (
        "dd_full ~ d_full_lag * (covid + y2021 + y2022) + log_assets + log_length"
    ),
    "robust_yeartier": "dd_yeartier ~ d_yeartier_lag * covid + log_assets + log_length",
    "robust_with_sivb": PRIMARY_FORMULA,
    # Alternative leader centroids: both models re-run against a commercial-only
    # tier and against a median centroid (appendix Table A5).
    "altcentroid_comm": "dd_comm ~ d_comm_lag * covid + log_assets + log_length",
    "altcentroid_comm_h3": (
        "dd_comm ~ d_comm_lag * (covid + y2021 + y2022) + log_assets + log_length"
    ),
    "altcentroid_median": "dd_median ~ d_median_lag * covid + log_assets + log_length",
    "altcentroid_median_h3": (
        "dd_median ~ d_median_lag * (covid + y2021 + y2022) + log_assets + log_length"
    ),
}


def follower_sample(panel: pl.DataFrame, include_sivb: bool = False) -> pl.DataFrame:
    groups = ["kbw", "failed_2023"] if include_sivb else ["kbw"]
    return panel.filter(~pl.col("is_leader"), pl.col("group").is_in(groups))


def commercial_tier(panel: pl.DataFrame) -> list[str]:
    """The main tier with its one investment bank swapped for a commercial one."""
    leaders = panel.filter(pl.col("is_leader"))["ticker"].unique().to_list()
    return [COMMERCIAL_TIER_SWAP.get(t, t) for t in leaders]


def commercial_followers(panel: pl.DataFrame) -> pl.DataFrame:
    """Followers under the commercial-only tier.

    The sample has to move with the tier, otherwise the bank promoted into the
    tier stays in its own follower set and the one demoted out of it is missing.
    Both swapped banks change side, so the count stays at 19.
    """
    return panel.filter(
        ~pl.col("ticker").is_in(commercial_tier(panel)), pl.col("group") == "kbw"
    )


def fit_raw(df: pl.DataFrame, formula: str):
    """Pooled OLS with firm-clustered SEs; returns the raw statsmodels fit."""
    # drop nulls on exactly the variables the formula uses, so the cluster
    # vector stays aligned with the rows patsy keeps
    used = set(re.findall(r"[A-Za-z_]\w*", formula)) & set(df.columns)
    data = df.drop_nulls(list(used)).to_pandas()  # statsmodels needs pandas
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["ticker"]}
    )


def fit_ols(df: pl.DataFrame, formula: str, name: str) -> pl.DataFrame:
    """Pooled OLS with firm-clustered SEs; returns a tidy coefficient table."""
    fit = fit_raw(df, formula)
    table = pl.DataFrame({
        "model": name,
        "term": list(fit.params.index),
        "coef": fit.params.values,
        "se": fit.bse.values,
        "t": fit.tvalues.values,
        "p": fit.pvalues.values,
        "ci_low": fit.conf_int()[0].values,
        "ci_high": fit.conf_int()[1].values,
    })
    print(f"\n=== {name} (n={int(fit.nobs)}, R²={fit.rsquared:.3f}, "
          f"clusters={fit.cov_kwds['groups'].nunique()}) ===")
    with pl.Config(float_precision=4, tbl_rows=-1):
        print(table.drop("model"))
    return table.with_columns(n=pl.lit(int(fit.nobs)), r2=pl.lit(fit.rsquared))


def brown_forsythe(followers: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Dispersion of D across followers per year + variance-homogeneity tests."""
    years = sorted(followers.filter(pl.col("fiscal_year") >= 2018)["fiscal_year"].unique())
    d_by_year = {y: followers.filter(pl.col("fiscal_year") == y)["d"].to_numpy() for y in years}

    rows = []
    stat, p = stats.levene(*d_by_year.values(), center="median")
    rows.append({"test": "all_years", "stat": stat, "p": p})
    for a, b in zip(years, years[1:]):
        stat, p = stats.levene(d_by_year[a], d_by_year[b], center="median")
        rows.append({"test": f"{a}_vs_{b}", "stat": stat, "p": p})
    tests = pl.DataFrame(rows)

    spread = (
        followers.group_by("fiscal_year")
        .agg(
            n=pl.len(),
            mean_d=pl.col("d").mean(),
            sd=pl.col("d").std(),
            iqr=pl.col("d").quantile(0.75) - pl.col("d").quantile(0.25),
        )
        .sort("fiscal_year")
    )
    print("\n=== Dispersion of D across followers ===")
    with pl.Config(float_precision=4):
        print(spread)
        print(tests)
    return tests, spread


def shapley_decomposition(panel: pl.DataFrame) -> pl.DataFrame:
    """Split each follower's ΔD into follower-movement and centroid-movement.

    D is measured against a reference point that moves, so a change in it can
    come from the follower or from the leaders, and only the first is what a
    mimetic account requires. Both orderings are averaged, which is the exact
    Shapley value of a two-player game and makes the components sum to ΔD.

    The mean columns understate how far the centroid travelled, because the
    followers sit on both sides of it and the two effects cancel; the mean
    absolute columns are what show that movement.
    """
    centroids = (
        panel.filter(pl.col("is_leader"))
        .group_by("fiscal_year")
        .agg(centroid=pl.col("score_mean").mean())
    )
    followers = (
        follower_sample(panel)
        .join(centroids, on="fiscal_year")
        .sort("ticker", "fiscal_year")
        .with_columns(
            score_lag=pl.col("score_mean").shift(1).over("ticker"),
            centroid_lag=pl.col("centroid").shift(1).over("ticker"),
        )
        .drop_nulls(["score_lag", "centroid_lag"])
    )

    s, s0 = pl.col("score_mean"), pl.col("score_lag")
    c, c0 = pl.col("centroid"), pl.col("centroid_lag")
    parts = followers.with_columns(
        follower=(((s - c0).abs() - (s0 - c0).abs()) + ((s - c).abs() - (s0 - c).abs())) / 2,
        centroid_move=(((s - c).abs() - (s - c0).abs()) + ((s0 - c).abs() - (s0 - c0).abs())) / 2,
        delta=(s - c).abs() - (s0 - c0).abs(),
    )

    table = (
        parts.group_by("fiscal_year")
        .agg(
            mean_dd=pl.col("delta").mean(),
            mean_follower=pl.col("follower").mean(),
            mean_centroid=pl.col("centroid_move").mean(),
            mean_abs_follower=pl.col("follower").abs().mean(),
            mean_abs_centroid=pl.col("centroid_move").abs().mean(),
        )
        .sort("fiscal_year")
    )

    residual = (parts["follower"] + parts["centroid_move"] - parts["delta"]).abs().max()
    assert residual < 1e-12, f"Shapley components do not sum to ΔD (max residual {residual})"

    print("\n=== Shapley decomposition of ΔD (follower vs. centroid movement) ===")
    with pl.Config(float_precision=5):
        print(table)
    return table


def run_analysis() -> None:
    panel = pl.read_parquet(FILING_PANEL_PATH)
    followers = follower_sample(panel)

    tables = [
        fit_ols(followers, FORMULAS["primary"], "primary"),
        fit_ols(followers, FORMULAS["resettlement_h3"], "resettlement_h3"),
        fit_ols(followers.filter(pl.col("fiscal_year") <= 2019),
                FORMULAS["convergent_validity"], "convergent_validity"),
        fit_ols(followers, FORMULAS["heterogeneity"], "heterogeneity"),
        fit_ols(followers, FORMULAS["robust_full_space"], "robust_full_space"),
        fit_ols(followers, FORMULAS["robust_full_space_h3"], "robust_full_space_h3"),
        fit_ols(followers, FORMULAS["robust_yeartier"], "robust_yeartier"),
        fit_ols(follower_sample(panel, include_sivb=True),
                FORMULAS["robust_with_sivb"], "robust_with_sivb"),
        fit_ols(commercial_followers(panel), FORMULAS["altcentroid_comm"],
                "altcentroid_comm"),
        fit_ols(commercial_followers(panel), FORMULAS["altcentroid_comm_h3"],
                "altcentroid_comm_h3"),
        fit_ols(followers, FORMULAS["altcentroid_median"], "altcentroid_median"),
        fit_ols(followers, FORMULAS["altcentroid_median_h3"], "altcentroid_median_h3"),
    ]

    tests, spread = brown_forsythe(followers)
    shapley = shapley_decomposition(panel)
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    pl.concat(tables).write_csv(RESULTS_TABLES / "regressions.csv")
    tests.write_csv(RESULTS_TABLES / "dispersion_tests.csv")
    spread.write_csv(RESULTS_TABLES / "dispersion_by_year.csv")
    shapley.write_csv(RESULTS_TABLES / "shapley.csv")
    print(f"\nSaved tables to {RESULTS_TABLES}")
