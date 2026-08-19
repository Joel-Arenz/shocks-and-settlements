"""Pipeline entry point. Toggle the stages to run, then:

    uv run python -m src.main

Stages run in the order below and each reads what the previous one wrote, so a
completed stage does not need re-running. `scrape` and `assets` both hit EDGAR
and both cache to data/raw/, so they are skipped automatically once their
output exists.
"""

from src.scraper import run_scraping
from src.assets import run_assets
from src.embeddings import run_embeddings
from src.panel import run_panel
from src.analysis import run_analysis

STAGES = {
    "scrape":    False,
    "assets":    False,
    "embed":     True,
    "panel":     True,
    "analyze":   True,
}

if __name__ == "__main__":
    if STAGES["scrape"]:    run_scraping()
    if STAGES["assets"]:    run_assets()
    if STAGES["embed"]:     run_embeddings()
    if STAGES["panel"]:     run_panel()
    if STAGES["analyze"]:   run_analysis()
