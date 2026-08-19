"""Stage 1 — Corpus: scrape Item 1A (Risk Factors) from 10-K filings.
"""

import os
import re
import time

import polars as pl
from dotenv import load_dotenv
from edgar import Company, set_identity

from src.config import CIK_OVERRIDES, COMPANIES, CORPUS_PATH, END_YEAR, START_YEAR

STUB_MAX_CHARS = 2_500
EX13_START_RE = re.compile(r"Risk Factors\s*(?:An|Making or continuing an)\s+investment\s+in")
EX13_END_RES = [
    re.compile(r"(?i)there are\s+factors not discussed"),
    re.compile(r"Executive Officers"),
    re.compile(r"Managing Committee"),
    re.compile(r"Recent Accounting Developments"),
    re.compile(r"Supplemental Information\s*\(unaudited\)"),
    re.compile(r"Explanation of GAAP and Non-GAAP"),
    re.compile(r"Management.s report on internal control"),
]
EX13_MIN_SECTION = 5_000

OVERCAPTURE_CHARS = 300_000
OVERCAPTURE_START_RE = re.compile(r"(?i)item\s+1a[.\s]+risk\s+factors")
ITEM_1B_RE = re.compile(r"(?i)item\s+1b")
MS_END_RES = [
    re.compile(r"Business\s+Segments"),
    re.compile(
        r"Management.s\s+Discussion\s+and\s+Analysis"
        r"(?:\s+of\s+Financial\s+Condition\s+and\s+Results\s+of\s+Operations)?"
        r"\s+(?:Introduction|Executive\s+Summary)"
    ),
]


def _repair_overcapture(text: str) -> str | None:
    """Re-slice an over-captured Item 1A extraction to the true section."""
    for m in OVERCAPTURE_START_RE.finditer(text):
        if not ITEM_1B_RE.search(text[m.end() : m.end() + 400]):
            start = m.start()
            e = ITEM_1B_RE.search(text, start + EX13_MIN_SECTION)
            return text[start : e.start()] if e else text[start:]
    ends = [e.start() for p in MS_END_RES if (e := p.search(text, EX13_MIN_SECTION))]
    return text[: min(ends)] if ends else None


def _item_1a_from_ex13(filing) -> str | None:
    """Extract the Risk Factors section from the filing's Exhibit 13, if any."""
    ex13 = next(
        (a for a in filing.attachments if str(a.document_type).upper().startswith("EX-13")),
        None,
    )
    if ex13 is None:
        return None
    text = ex13.text()
    m = EX13_START_RE.search(text)
    if not m:
        return None
    start = m.start()
    end = len(text)
    for pattern in EX13_END_RES:
        e = pattern.search(text, start + EX13_MIN_SECTION)
        if e:
            end = min(end, e.start())
    return text[start:end]


def scrape_company(ticker: str, group: str) -> list[dict]:
    """Return one row-dict per 10-K (START_YEAR-END_YEAR) with its Item 1A text."""
    rows: list[dict] = []
    company = Company(CIK_OVERRIDES.get(ticker, ticker))

    filings = company.get_filings(form="10-K").filter(
        date=f"{START_YEAR}-01-01:{END_YEAR}-12-31"
    )

    for filing in filings:
        try:
            tenk = filing.obj()
            item_1a = tenk["Item 1A"]
            source = "10-K"
            if not item_1a or len(item_1a) < STUB_MAX_CHARS:
                fallback = _item_1a_from_ex13(filing)
                if fallback:
                    item_1a, source = fallback, "EX-13"
            elif len(item_1a) > OVERCAPTURE_CHARS:
                repaired = _repair_overcapture(item_1a)
                if repaired:
                    item_1a, source = repaired, "10-K-repaired"
            if not item_1a:
                raise ValueError("Item 1A empty or missing")

            report_date = getattr(filing, "report_date", None)
            fiscal_year = int(str(report_date)[:4]) if report_date else None

            rows.append({
                "ticker": ticker,
                "group": group,
                "company": company.name,
                "cik": company.cik,
                "accession": filing.accession_no,
                "filing_date": str(filing.filing_date),
                "report_date": str(report_date) if report_date else None,
                "fiscal_year": fiscal_year,
                "char_count": len(item_1a),
                "extraction_source": source,
                "item_1a_text": item_1a,
            })
        except Exception as e:  # noqa: BLE001 — log and keep going
            print(f"    ! {ticker} {filing.filing_date}: {e}")
        time.sleep(0.2)  # be polite to SEC servers

    return rows


def run_scraping() -> None:
    load_dotenv()
    identity = os.getenv("USER_AGENT_SEC")
    if not identity:
        raise RuntimeError("USER_AGENT_SEC is not set (expected in .env)")
    set_identity(identity)

    all_rows: list[dict] = []
    for i, (ticker, group) in enumerate(COMPANIES.items(), start=1):
        print(f"[{i}/{len(COMPANIES)}] {ticker} ({group}) ...", end=" ")
        try:
            rows = scrape_company(ticker, group)
            all_rows.extend(rows)
            print(f"{len(rows)} filings")
        except Exception as e:  # noqa: BLE001
            print(f"FAILED: {e}")

    df = pl.DataFrame(all_rows)
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(CORPUS_PATH)
    print(f"\nSaved {df.height} filings to {CORPUS_PATH}")
