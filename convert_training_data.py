"""CLI script to convert large PaySim-style training CSVs into the FinGuard standard format."""

from __future__ import annotations

import argparse
import json

from finguard_parser.training_converter import convert_paysim_training_csv


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert PaySim-style training CSV (e.g. DATA.CSV.csv) into FinGuard standard schema + fraud labels."
    )
    parser.add_argument("input_csv", help="Path to training CSV (e.g. DATA.CSV.csv)")
    parser.add_argument(
        "-o",
        "--output",
        default="output/standardized_DATA.CSV.csv",
        help="Output standardised CSV path",
    )
    parser.add_argument(
        "-r",
        "--report",
        default="output/DATA_parsing_report.json",
        help="Output JSON report path",
    )
    args = parser.parse_args()

    summary = convert_paysim_training_csv(
        input_path=args.input_csv,
        output_csv=args.output,
        report_json=args.report,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
