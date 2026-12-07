"""CLI entry point for the FinGuard Transaction Parser."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from finguard_parser import parse_files


def _expand_inputs(inputs: list[str]) -> list[Path]:
    supported = {".csv", ".tsv", ".xlsx", ".xls", ".xlsm", ".pdf", ".txt"}
    resolved: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in supported:
                    resolved.append(child)
        else:
            resolved.append(p)
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="FinGuard Transaction Parser — standardise CSV, Excel, and PDF transaction files."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input file(s) or directory containing CSV, Excel, PDF, or text statements.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output/standardized_transactions.csv",
        help="Output path for standardised CSV (default: output/standardized_transactions.csv).",
    )
    parser.add_argument(
        "-r",
        "--report",
        default="output/parsing_report.json",
        help="Output path for JSON parsing report (default: output/parsing_report.json).",
    )
    parser.add_argument(
        "--no-ai-fallback",
        action="store_true",
        help="Disable optional GEMINI_API_KEY fallback for unfamiliar PDF layouts.",
    )

    args = parser.parse_args(argv)
    files = _expand_inputs(args.inputs)
    if not files:
        print("No supported input files found.", file=sys.stderr)
        return 1

    result = parse_files(
        files,
        output_csv=args.output,
        report_json=args.report,
        allow_ai_fallback=not args.no_ai_fallback,
    )

    summary = {
        "source_files": result.report.source_files,
        "total_records_detected": result.report.total_records_detected,
        "successfully_parsed": result.report.successfully_parsed,
        "records_requiring_review": result.report.records_requiring_review,
        "records_rejected": result.report.records_rejected,
        "failure_reasons": result.report.failure_reasons,
        "output_csv": str(result.output_csv) if result.output_csv else None,
        "report_json": str(result.report_json) if result.report_json else None,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
