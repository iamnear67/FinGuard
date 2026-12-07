"""CSV and tabular row-to-RawRecord extraction."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any
import re
import pandas as pd

from .column_mapper import ColumnMappingResult, map_columns
from .schema import RawRecord


def _clean_cell(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    text = str(val).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def dataframe_to_raw_records(
    df: pd.DataFrame,
    source_file: str,
    start_row: int = 2,
) -> tuple[list[RawRecord], ColumnMappingResult]:
    """Map a pandas DataFrame into RawRecord instances via conservative column aliases."""
    # Drop completely empty rows
    df = df.dropna(how="all").copy()
    columns = [str(c) for c in df.columns]
    col_map = map_columns(columns)

    if not col_map.is_viable:
        return [], col_map

    mapping = col_map.mapping
    records: list[RawRecord] = []

    for idx, (_, row) in enumerate(df.iterrows(), start=start_row):
        raw_dict = {str(k): _clean_cell(v) for k, v in row.items()}

        amount_val = _clean_cell(row[mapping["amount"]]) if "amount" in mapping else None
        tx_type_val = (
            _clean_cell(row[mapping["transaction_type"]])
            if "transaction_type" in mapping
            else None
        )

        # Support split Debit / Credit columns when unified amount is absent or empty
        if amount_val is None and ("debit_amount" in mapping or "credit_amount" in mapping):
            debit_val = (
                _clean_cell(row[mapping["debit_amount"]])
                if "debit_amount" in mapping
                else None
            )
            credit_val = (
                _clean_cell(row[mapping["credit_amount"]])
                if "credit_amount" in mapping
                else None
            )
            if debit_val is not None and credit_val is None:
                amount_val = debit_val
                tx_type_val = tx_type_val or "debit"
            elif credit_val is not None and debit_val is None:
                amount_val = credit_val
                tx_type_val = tx_type_val or "credit"
            elif debit_val is not None and credit_val is not None:
                # Ambiguous row with both debit and credit populated
                amount_val = debit_val
                tx_type_val = tx_type_val or "unknown"

        currency_val = (
            _clean_cell(row[mapping["currency"]])
            if "currency" in mapping
            else None
        ) or col_map.currency_hint

        records.append(
            RawRecord(
                source_file=source_file,
                row_number=idx,
                timestamp=(
                    _clean_cell(row[mapping["timestamp"]])
                    if "timestamp" in mapping
                    else None
                ),
                amount=amount_val,
                currency=currency_val,
                transaction_type=tx_type_val,
                payment_method=(
                    _clean_cell(row[mapping["payment_method"]])
                    if "payment_method" in mapping
                    else None
                ),
                counterparty=(
                    _clean_cell(row[mapping["counterparty"]])
                    if "counterparty" in mapping
                    else None
                ),
                counterparty_id=(
                    _clean_cell(row[mapping["counterparty_id"]])
                    if "counterparty_id" in mapping
                    else None
                ),
                description=(
                    _clean_cell(row[mapping["description"]])
                    if "description" in mapping
                    else None
                ),
                status=(
                    _clean_cell(row[mapping["status"]])
                    if "status" in mapping
                    else None
                ),
                reference_id=(
                    _clean_cell(row[mapping["reference_id"]])
                    if "reference_id" in mapping
                    else None
                ),
                raw_data=raw_dict,
            )
        )

    return records, col_map


def parse_csv_file(file_path: str | Path) -> tuple[list[RawRecord], ColumnMappingResult]:
    """Read a CSV or TSV file and extract RawRecords using conservative column mapping."""
    path = Path(file_path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else None

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            if delimiter is None:
                with path.open("r", encoding=encoding, newline="") as fh:
                    sample = fh.read(4096)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                    sep = dialect.delimiter
                except csv.Error:
                    sep = ","
            else:
                sep = delimiter

            df = pd.read_csv(path, sep=sep, encoding=encoding, dtype=str, keep_default_na=False)
            return dataframe_to_raw_records(df, source_file=path.name)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue

    raise ValueError(f"Unable to decode CSV file '{path.name}': {last_error}")
