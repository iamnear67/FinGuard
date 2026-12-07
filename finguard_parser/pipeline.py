"""End-to-end ingestion, standardisation, validation, and export pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .csv_parser import parse_csv_file
from .excel_parser import parse_excel_file
from .exporter import export_parsing_report, export_standardized_csv
from .file_detector import FileType, detect_file_type
from .gpay_parser import is_gpay_statement, parse_gpay_text
from .generic_parser import parse_generic_text
from .normalizer import normalize_record
from .pdf_extractor import parse_pdf_file
from .schema import ParsingReport, RawRecord, StandardTransaction
from .validator import validate_transactions


@dataclass
class PipelineResult:
    """Output of running the FinGuard parsing pipeline."""

    transactions: list[StandardTransaction]
    report: ParsingReport
    output_csv: Path | None = None
    report_json: Path | None = None


def _ingest_single_file(
    file_path: Path,
    report: ParsingReport,
    allow_ai_fallback: bool = True,
) -> list[RawRecord]:
    file_type = detect_file_type(file_path)
    report.source_files.append(file_path.name)

    if file_type == FileType.CSV:
        records, col_map = parse_csv_file(file_path)
        if not col_map.is_viable:
            msg = (
                f"Could not identify required columns {col_map.missing_critical}. "
                f"Mapped: {col_map.mapping}; Unmapped: {col_map.unmapped_columns}"
            )
            report.file_warnings.append({"file": file_path.name, "error": msg})
            report.add_reason("missing_required_columns")
        return records

    if file_type == FileType.EXCEL:
        records, col_map = parse_excel_file(file_path)
        if not col_map.is_viable:
            msg = (
                f"Could not identify required columns {col_map.missing_critical}. "
                f"Mapped: {col_map.mapping}; Unmapped: {col_map.unmapped_columns}"
            )
            report.file_warnings.append({"file": file_path.name, "error": msg})
            report.add_reason("missing_required_columns")
        return records

    if file_type == FileType.PDF:
        records, strategy, warnings = parse_pdf_file(
            file_path, allow_ai_fallback=allow_ai_fallback
        )
        for warn in warnings:
            report.file_warnings.append(
                {"file": file_path.name, "strategy": strategy, "warning": warn}
            )
            report.add_reason(warn)
        return records

    if file_type == FileType.TEXT:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        if is_gpay_statement(text):
            return parse_gpay_text(text, source_file=file_path.name)
        return parse_generic_text(text, source_file=file_path.name)

    report.file_warnings.append(
        {"file": file_path.name, "error": f"Unsupported file format: {file_path.suffix}"}
    )
    report.add_reason("unsupported_file_format")
    return []


def parse_files(
    input_paths: list[str | Path],
    output_csv: str | Path | None = None,
    report_json: str | Path | None = None,
    allow_ai_fallback: bool = True,
) -> PipelineResult:
    """Ingest one or more transaction files, standardise, validate, and optionally export."""
    report = ParsingReport()
    raw_records: list[RawRecord] = []

    for p in input_paths:
        path = Path(p)
        raw_records.extend(
            _ingest_single_file(path, report=report, allow_ai_fallback=allow_ai_fallback)
        )

    normalised_items: list[tuple[StandardTransaction, RawRecord, list[str]]] = []
    for idx, raw in enumerate(raw_records, start=1):
        txn_id = f"FG-{idx:06d}"
        txn, norm_warnings = normalize_record(raw, transaction_id=txn_id)
        normalised_items.append((txn, raw, norm_warnings))

    accepted, report = validate_transactions(normalised_items, report=report)

    csv_path = export_standardized_csv(accepted, output_csv) if output_csv else None
    rep_path = export_parsing_report(report, report_json) if report_json else None

    return PipelineResult(
        transactions=accepted,
        report=report,
        output_csv=csv_path,
        report_json=rep_path,
    )


def parse_raw_text(
    text: str,
    source_name: str = "raw_text.txt",
) -> PipelineResult:
    """Parse raw or AI-transcribed statement text directly into the standard schema."""
    report = ParsingReport(source_files=[source_name])
    if is_gpay_statement(text):
        raw_records = parse_gpay_text(text, source_file=source_name)
    else:
        raw_records = parse_generic_text(text, source_file=source_name)

    packed: list[tuple[StandardTransaction, RawRecord, list[str]]] = []
    for idx, raw in enumerate(raw_records, start=1):
        txn, norm_warnings = normalize_record(raw, transaction_id=f"FG-{idx:06d}")
        packed.append((txn, raw, norm_warnings))

    accepted, report = validate_transactions(packed, report=report)
    return PipelineResult(transactions=accepted, report=report)
