"""Shared configuration: paths, corpus rules, axis anchors, model choices.

Every methodological constant lives here so the pipeline stages and the
notebooks agree on one source of truth. Anything in this file is a research
decision (see docs/methodological_decisions.md), not a technical detail.
"""

from pathlib import Path

# --- Paths ------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
RESULTS_FIGURES = REPO_ROOT / "results" / "figures"
RESULTS_TABLES = REPO_ROOT / "results" / "tables"
# Paper-ready assets: vector PDFs and \input-ready booktabs bodies. These live
# beside main.tex so the LaTeX project is self-contained; main.tex reads figures
# via \graphicspath and pulls every table body from PAPER_TABLES, so nothing in
# the paper is retyped by hand.
PAPER_FIGURES = REPO_ROOT / "latex-writing" / "figures"
PAPER_TABLES = REPO_ROOT / "latex-writing" / "tables"

CORPUS_PATH = DATA_RAW / "item_1a_corpus.parquet"
ASSETS_PATH = DATA_RAW / "assets.parquet"
MARKET_DATA_PATH = DATA_RAW / "market_data.parquet"
CLEAN_CORPUS_PATH = DATA_PROCESSED / "corpus_clean.parquet"
CHUNK_SCORES_PATH = DATA_PROCESSED / "chunk_scores.parquet"
FILING_SCORES_PATH = DATA_PROCESSED / "filing_scores.parquet"
FILING_VECTORS_PATH = DATA_PROCESSED / "filing_vectors.parquet"
FILING_PANEL_PATH = DATA_PROCESSED / "filing_panel.parquet"
# Loughran-McDonald master dictionary (1993-2014 vintage, as distributed with
# pysentiment2) — source of the high-pole axis anchors, kept in-repo for
# reproducibility. Cite: Loughran & McDonald (2011, J. Finance).
LM_DICTIONARY_PATH = DATA_RAW / "lm_master_dictionary_2014.csv"

# --- Scraping (stage 1) -------------------------------------------------------
# Filing dates 2018-2023 capture fiscal years 2017-2022 (10-Ks are filed ~2
# months after fiscal year end); FY2017 is the lag year.
START_YEAR, END_YEAR = 2018, 2023

# ticker: group — the sampling frame (a research decision, not a technical one).
# "kbw": KBW Nasdaq Bank Index constituents, retrieved 2026-07-14 — the index is
#   the empirical field definition, which is why GS and MS are in (bank holding
#   companies since 2008; GS lands in the leader tier by FY2019 assets).
# "failed_2023": former constituent that failed in March 2023, scraped for the
#   survivorship robustness check only — NOT part of the main sample. Only SVB
#   is includable: First Republic and Signature had no holding company and were
#   FDIC-registered (Exchange Act §12(i)), so their annual reports are not on
#   EDGAR at all.
COMPANIES = {
    "JPM": "kbw", "BAC": "kbw", "C": "kbw", "WFC": "kbw", "GS": "kbw",
    "MS": "kbw", "USB": "kbw", "PNC": "kbw", "TFC": "kbw", "COF": "kbw",
    "BK": "kbw",  # BNY Mellon — index lists post-2025 ticker BNY; EDGAR resolves BK
    "STT": "kbw", "NTRS": "kbw", "MTB": "kbw", "FITB": "kbw", "HBAN": "kbw",
    "KEY": "kbw", "RF": "kbw", "CFG": "kbw", "ZION": "kbw", "EWBC": "kbw",
    "FHN": "kbw", "PNFP": "kbw", "WAL": "kbw",
    "SIVB": "failed_2023",
}

# Ticker→CIK overrides where SEC's ticker table misleads:
# - SIVB is deregistered and gone from the table (verified: CIK resolves to
#   SVB FINANCIAL GROUP, 6 10-Ks).
# - PNFP's ticker now points to a new 2026 EDGAR entity (CIK 2082866, one 10-K,
#   likely a reorganization); the FY2017-2022 filings live under the old CIK
#   (verified: PINNACLE FINANCIAL PARTNERS INC, 6 10-Ks).
CIK_OVERRIDES = {"SIVB": 719739, "PNFP": 1115055}

# --- Leader tier ----------------------------------------------------------------
# Top LEADER_TIER_SIZE banks by us-gaap:Assets in fiscal year LEADER_RANK_FY
# (pre-shock), held fixed across the window. Per-year re-ranking is a robustness
# check. Expected FY2019 tier: JPM, BAC, C, WFC, GS.
LEADER_TIER_SIZE = 5
LEADER_RANK_FY = 2019

# Alternative centroids (appendix Table A5). The tier draws a binary line through
# a structure field theory treats as graded, so the models are re-run two other
# ways: swapping the one investment bank in the tier for the next largest bank
# whose business is primarily commercial, and taking the median of the leader
# scores instead of their mean (which limits the pull of any single leader).
COMMERCIAL_TIER_SWAP = {"GS": "USB"}

# --- Corpus cleaning -----------------------------------------------------------
# Old-corpus breakage (BK/USB/WFC pointer stubs, per notebooks/02_exploration)
# is fixed by the EX-13 fallback in scraper.py. MS over-captured (~5x peers) in
# the old corpus — re-check after the KBW rescrape before dropping anything.
BROKEN_TICKERS: list[str] = []
# Anything shorter than this is a cross-reference stub, not a real disclosure.
MIN_CHAR_COUNT = 2_000

# --- Chunking -----------------------------------------------------------------
# MiniLM truncates at 256 tokens (~200 words), so chunks must stay below that.
CHUNK_MAX_WORDS = 180
CHUNK_MIN_WORDS = 20

# --- Embedding + axis (stage 2) ------------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384-dim, fast; swap for robustness checks

# Bipolar "risk salience" axis anchors (SemAxis: An, Kwak & Ahn 2018).
#
# HIGH POLE — derived from the Loughran-McDonald dictionary (LM_DICTIONARY_PATH),
# decided 2026-07-15. Selection rules (re-derivable, see notes/methodological-decisions.md):
#   R1  category membership: LM Uncertainty resp. LM Negative ("volatility"
#       carries both flags and is assigned to Uncertainty)
#   R2  exclude words also carrying an LM Modal flag (may/could/might/possible —
#       function words, meaningless as standalone embedding anchors)
#   R3  exclude remaining function words: only "against" (a preposition LM tags
#       Negative because of litigation contexts)
#   R4  collapse inflectional families (risk/risks, adverse/adversely, ...),
#       keep the most corpus-frequent form
#   R5  take the top 8 per category by frequency in the cleaned KBW corpus
ANCHORS_HIGH_UNCERTAINTY = [
    # LM Uncertainty (folded-family corpus counts in parentheses)
    "risk",         # (17,063)
    "dependent",    # (2,231)
    "exposure",     # (2,009)
    "uncertainty",  # (1,850)
    "volatility",   # (1,562)
    "anticipated",  # (1,092)
    "assumptions",  # (902)
    "predict",      # (665)
]
ANCHORS_HIGH_NEGATIVE = [
    # LM Negative
    "adversely",    # (10,379)
    "losses",       # (7,898)
    "failure",      # (4,759)
    "negatively",   # (3,838)
    "damage",       # (1,690)
    "litigation",   # (1,513)
    "harm",         # (1,296)
    "penalties",    # (1,154)
]
# The axis takes the high pole as one set; the two categories are kept apart
# above so that the appendix table can report them as the derivation produced
# them, eight per category under R5.
ANCHORS_HIGH = ANCHORS_HIGH_UNCERTAINTY + ANCHORS_HIGH_NEGATIVE
# LOW POLE — curated (LM has no "calm" category), but every term is verified to
# carry NO LM Negative/Uncertainty/Modal flag, and each is the antonymic
# counterpart of a high-pole family: stable↔volatility, predictable↔uncertainty,
# controlled/mitigated↔failure/harm, sound↔adversely. "stable" is LM Positive.
ANCHORS_LOW = [
    "stable", "routine", "manageable", "ordinary", "resilient",
    "mitigated", "controlled", "predictable", "sound",
]

# --- Analysis (stages 3-4) ------------------------------------------------------
# COVID_t = 1 for fiscal year 2020: those 10-Ks are filed in early 2021 and
# report on the full pandemic year. 2021/2022 get separate dummies (H3).
SHOCK_YEAR = 2020
