"""Stage c, #14 and #15: Merton and calibrated Merton spreads for the panel's train and valid months.

Writes reports/c_merton.csv (each model spread against the observed spread, by grade and maturity)
and reports/c_merton_coverage.csv (bond-months by outcome). Totals only.

Run from the repo root: python -m scripts.c_merton
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import REPO_ROOT, load_config
from src.merton import RATE_AT_MATURITY, merton_summary, panel_calibrated_spreads, panel_spreads
from src.panel import load_panel

logger = logging.getLogger(__name__)

REPORTS = REPO_ROOT / "reports"


def main() -> None:
    """Price each bond with both models and write the two tables."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    panel = load_panel(["train", "valid"], extra_columns=[RATE_AT_MATURITY])
    spreads, merton_counts = panel_spreads(panel)
    spreads, calibrated_counts = panel_calibrated_spreads(spreads, load_config()["calibrated_merton"])
    models = {"merton": "merton_spread_bps", "calibrated_merton": "calibrated_spread_bps"}
    merton_summary(spreads, models).to_csv(REPORTS / "c_merton.csv", index=False)
    coverage = pd.DataFrame([{"model": model, "outcome": outcome, "bond_months": n}
                             for model, counts in (("merton", merton_counts), ("calibrated_merton", calibrated_counts))
                             for outcome, n in counts.items()])
    coverage.to_csv(REPORTS / "c_merton_coverage.csv", index=False)
    logger.info("Merton: %s. Calibrated Merton: %s", merton_counts, calibrated_counts)


if __name__ == "__main__":
    main()
