"""Stage 1b — Size variable: total assets per bank-year from SEC XBRL.

us-gaap:Assets at each fiscal year end serves three roles in the design:
the leader-tier definition (top 5 at FY2019, held fixed), the convergent-
validity regressor (firm size vs. distance), and the log-assets control.

Writes:
- data/raw/assets.parquet   one row per bank-year (ticker, group, fiscal_year,
                            total_assets), cached until deleted
"""

import os
import time

import httpx
import polars as pl
from dotenv import load_dotenv

from src.config import ASSETS_PATH, CORPUS_PATH, LEADER_RANK_FY, LEADER_TIER_SIZE


def fetch_total_assets(cik: int, user_agent: str) -> pl.DataFrame:
    """us-gaap:Assets from the SEC companyconcept API, 10-K values only."""
    url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/Assets.json"
    resp = httpx.get(url, headers={"User-Agent": user_agent}, timeout=30)
    resp.raise_for_status()
    facts = resp.json()["units"]["USD"]
    df = pl.DataFrame([
        {"end": f["end"], "total_assets": f["val"]}
        for f in facts
        if f.get("form") == "10-K"
    ])
    return df.unique(subset="end", keep="last").with_columns(
        pl.col("end").str.to_date("%Y-%m-%d")
    )


def leader_tier(assets: pl.DataFrame) -> list[str]:
    """Top LEADER_TIER_SIZE banks by assets in the pre-shock ranking year.

    Only the main sample (group == "kbw") is eligible; robustness banks are not.
    """
    return (
        assets.filter(
            (pl.col("group") == "kbw") & (pl.col("fiscal_year") == LEADER_RANK_FY)
        )
        .sort("total_assets", descending=True)["ticker"]
        .head(LEADER_TIER_SIZE)
        .to_list()
    )


def run_assets() -> pl.DataFrame:
    if ASSETS_PATH.exists():
        print(f"Using cached assets: {ASSETS_PATH}")
        return pl.read_parquet(ASSETS_PATH)

    load_dotenv()
    user_agent = os.getenv("USER_AGENT_SEC")
    if not user_agent:
        raise RuntimeError("USER_AGENT_SEC is not set (expected in .env)")

    filings = (
        pl.read_parquet(CORPUS_PATH)
        .select("ticker", "group", "cik", "fiscal_year", "report_date")
        .with_columns(pl.col("report_date").str.to_date("%Y-%m-%d"))
    )

    frames = []
    for ticker, cik in filings.select("ticker", "cik").unique().iter_rows():
        try:
            frames.append(
                fetch_total_assets(cik, user_agent).with_columns(ticker=pl.lit(ticker))
            )
        except Exception as e:  # noqa: BLE001 — log and keep going
            print(f"    ! assets failed for {ticker}: {e}")
        time.sleep(0.15)  # SEC asks for <= 10 requests/second

    assets = (
        filings.join(
            pl.concat(frames),
            left_on=["ticker", "report_date"],
            right_on=["ticker", "end"],
            how="left",
        )
        .select("ticker", "group", "fiscal_year", "total_assets")
        .sort("ticker", "fiscal_year")
    )
    ASSETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    assets.write_parquet(ASSETS_PATH)
    n = assets["total_assets"].is_not_null().sum()
    print(f"Saved {assets.height} bank-years to {ASSETS_PATH} ({n} with assets)")
    return assets
