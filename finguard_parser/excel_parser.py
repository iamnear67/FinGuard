"""Excel (.xlsx, .xls) transaction parser."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .column_mapper import ColumnMappingResult, map_columns
from .csv_parser import dataframe_to_raw_records
from .schema import RawRecord


def _find_header_row(raw_df: pd.DataFrame, max_scan_rows: int = 15) -> int | None:
    """Find the first row that yields a viable column mapping when leading banner rows exist."""
    limit = min(len(raw_df), max_scan_rows)
    for idx in range(limit):
        row_vals = [str(v).strip() for v in raw_df.iloc[idx].tolist()]
        if sum(1 for v in row_vals if v and v.lower() != "nan") < 2:
            continue
        if map_columns(row_vals).is_viable:
            return idx
    return None


def parse_excel_file(file_path: str | Path) -> tuple[list[RawRecord], ColumnMappingResult]:
    """Parse an Excel workbook by locating the sheet and header row with transaction columns."""
    path = Path(file_path)
    excel = pd.ExcelFile(path)

    best_mapping: ColumnMappingResult | None = None
    for sheet_name in excel.sheet_names:
        # First try standard row-0 header
        df = pd.read_excel(excel, sheet_name=sheet_name, dtype=str)
        records, col_map = dataframe_to_raw_records(df, source_file=path.name)
        if col_map.is_viable:
            return records, col_map

        # Fallback: scan leading rows in case the sheet has a title/summary block above the table
        raw_df = pd.read_excel(excel, sheet_name=sheet_name, header=None, dtype=str)
        header_idx = _find_header_row(raw_df)
        if header_idx is not None:
            df_offset = pd.read_excel(excel, sheet_name=sheet_name, header=header_idx, dtype=str)
            records, col_map = dataframe_to_raw_records(
                df_offset, source_file=path.name, start_row=header_idx + 2
            )
            if col_map.is_viable:
                return records, col_map

        if best_mapping is None:
            best_mapping = col_map

    return [], best_mapping or map_columns([])
