"""Chunked streaming converter for large training CSVs (e.g., PaySim DATA.CSV.csv)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .schema import STANDARD_COLUMNS

TRAINING_COLUMNS: tuple[str, ...] = STANDARD_COLUMNS + ("is_fraud", "is_flagged_fraud")

PAYSIM_TYPE_TO_DIRECTION: dict[str, str] = {
    "CASH_IN": "credit",
    "CASH_OUT": "debit",
    "PAYMENT": "debit",
    "TRANSFER": "debit",
    "DEBIT": "debit",
}

PAYSIM_TYPE_TO_METHOD: dict[str, str] = {
    "TRANSFER": "bank transfer",
    "CASH_IN": "cash_in",
    "CASH_OUT": "cash_out",
    "PAYMENT": "payment",
    "DEBIT": "debit",
}

KNOWN_STANDARD_MAPPINGS: dict[str, str] = {
    "amount": "amount",
    "type": "transaction_type / payment_method / description",
    "nameDest": "counterparty_id",
    "isFraud": "is_fraud (retained per request)",
    "isFlaggedFraud": "is_flagged_fraud (retained per request)",
}


def convert_paysim_training_csv(
    input_path: str | Path,
    output_csv: str | Path,
    report_json: str | Path | None = None,
    chunksize: int = 500_000,
) -> dict[str, object]:
    """Stream-convert a large PaySim-format CSV into FinGuard standard schema + fraud labels."""
    in_path = Path(input_path)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header_cols = list(pd.read_csv(in_path, nrows=0).columns)
    excluded_columns = [c for c in header_cols if c not in KNOWN_STANDARD_MAPPINGS]

    total_rows = 0
    valid_rows = 0
    review_rows = 0
    rejected_rows = 0
    fraud_count = 0
    flagged_fraud_count = 0
    failure_reasons: dict[str, int] = {}

    row_offset = 0
    first_chunk = True

    for chunk in pd.read_csv(in_path, chunksize=chunksize):
        n = len(chunk)
        total_rows += n

        # Vectorized validation checks
        amt_num = pd.to_numeric(chunk["amount"], errors="coerce")
        invalid_amt_mask = amt_num.isna() | (amt_num < 0)
        rej_n = int(invalid_amt_mask.sum())
        rejected_rows += rej_n
        if rej_n:
            failure_reasons["invalid_or_missing_amount"] = (
                failure_reasons.get("invalid_or_missing_amount", 0) + rej_n
            )

        clean = chunk.loc[~invalid_amt_mask].copy()
        clean_amt = amt_num.loc[~invalid_amt_mask].round(2)

        tx_type_series = clean["type"].astype(str).str.strip().str.upper()
        direction = tx_type_series.map(PAYSIM_TYPE_TO_DIRECTION).fillna("unknown")
        method = tx_type_series.map(PAYSIM_TYPE_TO_METHOD).fillna("")

        unknown_dir_n = int((direction == "unknown").sum())
        if unknown_dir_n:
            review_rows += unknown_dir_n
            failure_reasons["unknown_transaction_type"] = (
                failure_reasons.get("unknown_transaction_type", 0) + unknown_dir_n
            )

        # Missing calendar timestamp is inherent to PaySim (only integer `step` exists)
        missing_ts_n = len(clean)
        failure_reasons["missing_calendar_timestamp_step_only"] = (
            failure_reasons.get("missing_calendar_timestamp_step_only", 0) + missing_ts_n
        )

        valid_rows += len(clean) - unknown_dir_n

        is_fraud_s = pd.to_numeric(clean["isFraud"], errors="coerce").fillna(0).astype(int)
        is_flagged_s = (
            pd.to_numeric(clean["isFlaggedFraud"], errors="coerce").fillna(0).astype(int)
        )
        fraud_count += int((is_fraud_s == 1).sum())
        flagged_fraud_count += int((is_flagged_s == 1).sum())

        ids = [f"FG-{i:07d}" for i in range(row_offset + 1, row_offset + 1 + len(clean))]
        row_offset += len(clean)

        out_df = pd.DataFrame(
            {
                "transaction_id": ids,
                "timestamp": "",
                "amount": clean_amt.values,
                "currency": "",
                "transaction_type": direction.values,
                "payment_method": method.values,
                "counterparty": "",
                "counterparty_id": clean["nameDest"].astype(str).values,
                "description": tx_type_series.values,
                "status": "unknown",
                "reference_id": "",
                "source_file": in_path.name,
                "is_fraud": is_fraud_s.values,
                "is_flagged_fraud": is_flagged_s.values,
            },
            columns=list(TRAINING_COLUMNS),
        )

        out_df.to_csv(
            out_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
            encoding="utf-8",
        )
        first_chunk = False

    summary: dict[str, object] = {
        "source_file": in_path.name,
        "output_csv": str(out_path),
        "total_records_detected": total_rows,
        "successfully_mapped_rows": valid_rows,
        "rows_with_unknown_direction": review_rows,
        "records_rejected": rejected_rows,
        "is_fraud_positive_count": fraud_count,
        "is_flagged_fraud_positive_count": flagged_fraud_count,
        "mapped_columns": KNOWN_STANDARD_MAPPINGS,
        "excluded_columns": excluded_columns,
        "notes_and_reasons": failure_reasons,
    }

    if report_json is not None:
        rep_path = Path(report_json)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
