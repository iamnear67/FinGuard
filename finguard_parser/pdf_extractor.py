"""PDF text and table extraction orchestrator."""

from __future__ import annotations

from pathlib import Path

import pdfplumber

from .generic_parser import (
    ai_extract_transactions_from_text,
    parse_generic_text,
    parse_pdf_tables,
)
from .gpay_parser import is_gpay_statement, parse_gpay_text
from .schema import RawRecord


def extract_pdf_content(file_path: str | Path) -> tuple[str, list[list[list[str | None]]]]:
    """Extract text (preserving inter-word spaces) and structured tables from a PDF."""
    path = Path(file_path)
    pages_text: list[str] = []
    tables: list[list[list[str | None]]] = []

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            # x_tolerance=1.5 prevents Google Pay PDF column spacing from collapsing
            text = page.extract_text(x_tolerance=1.5) or ""
            if text.strip():
                pages_text.append(text)
            for tbl in page.extract_tables() or []:
                if tbl:
                    tables.append(tbl)

    return "\n".join(pages_text), tables


def parse_pdf_file(
    file_path: str | Path,
    allow_ai_fallback: bool = True,
) -> tuple[list[RawRecord], str, list[str]]:
    """Parse a PDF transaction file via deterministic extractors first, then optional AI fallback.

    Returns:
        (records, strategy_used, warnings)
    """
    path = Path(file_path)
    text, tables = extract_pdf_content(path)
    warnings: list[str] = []

    if not text.strip() and not tables:
        return [], "empty_pdf", ["pdf_contains_no_extractable_text_or_tables"]

    # 1. Google Pay text layout (handles multi-line, missing spaces, and flattened AI text)
    if is_gpay_statement(text):
        records = parse_gpay_text(text, source_file=path.name)
        if records:
            return records, "gpay_text", warnings
        warnings.append("gpay_signature_detected_but_no_records_parsed")

    # 2. Structured tabular PDFs
    if tables:
        table_records = parse_pdf_tables(tables, source_file=path.name)
        if table_records:
            return table_records, "pdf_table", warnings

    # 3. Generic text-based PDFs
    generic_records = parse_generic_text(text, source_file=path.name)
    if generic_records:
        return generic_records, "generic_text", warnings

    # 4. Optional environment-gated AI fallback on extracted text (never raw bytes)
    if allow_ai_fallback and text.strip():
        ai_records, ai_err = ai_extract_transactions_from_text(text, source_file=path.name)
        if ai_err:
            warnings.append(ai_err)
        if ai_records:
            return ai_records, "ai_fallback", warnings

    warnings.append("unable_to_parse_pdf_layout")
    return [], "unparsed", warnings
