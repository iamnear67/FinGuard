"""Standardised CSV and JSON parsing report exporters."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .schema import STANDARD_COLUMNS, ParsingReport, StandardTransaction


def export_standardized_csv(
    transactions: list[StandardTransaction],
    output_path: str | Path,
) -> Path:
    """Export standardised transactions to CSV with the exact 12-column FinGuard schema."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(STANDARD_COLUMNS))
        writer.writeheader()
        for txn in transactions:
            writer.writerow(txn.to_dict())

    return path


def export_parsing_report(report: ParsingReport, report_path: str | Path) -> Path:
    """Export the structured parsing & validation audit report as JSON."""
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2, ensure_ascii=False)

    return path
