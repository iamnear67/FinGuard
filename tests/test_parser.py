"""Comprehensive tests for the FinGuard transaction parser."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from finguard_parser import STANDARD_COLUMNS, parse_files, parse_raw_text
from finguard_parser.generic_parser import parse_pdf_tables

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_gpay_flattened_prompt_example_and_edge_cases() -> None:
    """Test concatenated, spaceless boundaries, commas, decimals, credit/debit, parentheses, and malformed records."""
    sample_text = (
        "Google Pay Transaction Statement Account & Summary Details "
        "Statement Period: 01 July 2025 - 30 September 2025 "
        "Total Sent: ₹88,107.90 Total Received: ₹120 "
        "Transactions Date & Time Type / Party UPI Transaction ID Account Amount "
        "02 Jul, 2025, 05:37 PM Paid to Airtel Prepaid 518392609868 State Bank of India 4858 ₹26"
        "09 Jul, 2025, 02:17 PM Paid to Tata Play DTH (formerly Tata Sky) 519017843650 State Bank of India 4858 ₹202.90"
        "15 Jul, 2025, 11:07 PM Received from Rahul Sharma (Split Bill) 556221478716 State Bank of India 4858 ₹1,250.75"
        "19 Aug, 2025, 09:31 PM Unknown Merchant ₹99.00"
    )

    result = parse_raw_text(sample_text, source_name="gpay_sample.txt")
    txns = result.transactions
    report = result.report

    # Statement summaries must NOT be parsed as transactions
    assert report.total_records_detected == 4
    assert len(txns) == 4

    # 1. Debit with concatenated boundary ₹2609 -> ₹26
    t1 = txns[0]
    assert t1.timestamp == "2025-07-02 17:37:00"
    assert t1.amount == 26.0
    assert t1.currency == "INR"
    assert t1.transaction_type == "debit"
    assert t1.payment_method == "UPI"
    assert t1.counterparty == "Airtel Prepaid"
    assert t1.counterparty_id == ""
    assert t1.reference_id == "518392609868"
    assert t1.status == "unknown"
    assert "State Bank of India 4858" not in t1.counterparty

    # 2. Decimal amount & counterparty with parentheses
    t2 = txns[1]
    assert t2.timestamp == "2025-07-09 14:17:00"
    assert t2.amount == 202.9
    assert t2.transaction_type == "debit"
    assert t2.counterparty == "Tata Play DTH (formerly Tata Sky)"
    assert t2.reference_id == "519017843650"

    # 3. Credit with comma-formatted amount
    t3 = txns[2]
    assert t3.timestamp == "2025-07-15 23:07:00"
    assert t3.amount == 1250.75
    assert t3.transaction_type == "credit"
    assert t3.counterparty == "Rahul Sharma (Split Bill)"
    assert t3.reference_id == "556221478716"

    # 4. Malformed record missing direction and 12-digit UPI ID -> flagged for review, not discarded
    t4 = txns[3]
    assert t4.amount == 99.0
    assert t4.transaction_type == "unknown"
    assert t4.reference_id == ""
    assert report.successfully_parsed == 3
    assert report.records_requiring_review == 1
    assert report.records_rejected == 0
    assert "unknown_transaction_type" in report.review_items[0].reasons
    assert "missing_upi_transaction_id" in report.review_items[0].reasons


def test_real_gpay_pdf_in_workspace() -> None:
    """Verify the actual 17-page Google Pay PDF in the workspace extracts all 146 transactions accurately."""
    pdf_path = ROOT_DIR / "gpay-statement-20250701-20250930_compress.pdf"
    assert pdf_path.exists()

    result = parse_files([pdf_path])
    assert result.report.total_records_detected == 146
    assert result.report.records_rejected == 0
    assert len(result.transactions) == 146

    total_debit = round(
        sum(t.amount for t in result.transactions if t.transaction_type == "debit" and t.amount), 2
    )
    total_credit = round(
        sum(t.amount for t in result.transactions if t.transaction_type == "credit" and t.amount), 2
    )
    assert total_debit == 88107.90
    assert total_credit == 120.00
    assert all(t.currency == "INR" for t in result.transactions)
    assert all(t.payment_method == "UPI" for t in result.transactions)
    assert all(len(t.reference_id) == 12 for t in result.transactions)


def test_workspace_csv_files(tmp_path: Path) -> None:
    """Verify both default.csv and bank_transactions_data_2.csv parse cleanly with conservative mapping."""
    out_csv = tmp_path / "std.csv"
    rep_json = tmp_path / "rep.json"

    result = parse_files(
        [ROOT_DIR / "default.csv", ROOT_DIR / "bank_transactions_data_2.csv"],
        output_csv=out_csv,
        report_json=rep_json,
    )

    assert result.report.total_records_detected == 20 + 2512
    assert result.report.records_rejected == 0
    assert out_csv.exists()
    assert rep_json.exists()

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == STANDARD_COLUMNS
        rows = list(reader)

    assert len(rows) == 2532

    # Spot-check default.csv row 2 (UPI narration enrichment)
    swiggy = next(r for r in rows if r["reference_id"] == "TXN982374102")
    assert swiggy["timestamp"] == "2026-11-02"
    assert float(swiggy["amount"]) == 485.0
    assert swiggy["currency"] == "INR"
    assert swiggy["transaction_type"] == "debit"
    assert swiggy["payment_method"] == "UPI"
    assert swiggy["counterparty"] == "SWIGGY"
    assert swiggy["counterparty_id"] == "swiggy@axisbank"
    assert swiggy["status"] == "completed"

    # Spot-check bank_transactions_data_2.csv (conservative mapping: TransactionDate, not PreviousTransactionDate)
    tx1 = next(r for r in rows if r["reference_id"] == "TX000001")
    assert tx1["timestamp"] == "2023-04-11 16:29:14"
    assert float(tx1["amount"]) == 14.09
    assert tx1["currency"] == ""  # Not fabricated
    assert tx1["status"] == "unknown"  # Not fabricated
    assert tx1["counterparty_id"] == "M015"
    assert tx1["payment_method"] == "ATM"


def test_excel_aliases_and_validation_checks(tmp_path: Path) -> None:
    """Test Excel (.xlsx) ingestion with leading title rows, alias headers, duplicates, and bad rows."""
    xlsx_path = tmp_path / "sample_statement.xlsx"
    df = pd.DataFrame(
        [
            {
                "Timestamp": "2025-08-01 10:15:00",
                "Value": "1,499.50",
                "Payee": "Amazon India",
                "UPI ID": "521300000001",
                "DR/CR": "Debit",
                "Mode": "UPI",
                "Currency": "INR",
                "Remarks": "Headphones",
                "State": "Completed",
            },
            {
                "Timestamp": "2025-08-02 11:00:00",
                "Value": "500.00",
                "Payee": "Refund",
                "UPI ID": "521300000001",  # Duplicate reference_id -> review
                "DR/CR": "Credit",
                "Mode": "UPI",
                "Currency": "INR",
                "Remarks": "Cashback",
                "State": "Success",
            },
            {
                "Timestamp": "not-a-date",
                "Value": "bad-amount",
                "Payee": "Broken Row",
                "UPI ID": "521300000002",
                "DR/CR": "Debit",
                "Mode": "Card",
                "Currency": "INR",
                "Remarks": "Corrupt",
                "State": "Failed",
            },
        ]
    )
    df.to_excel(xlsx_path, index=False, startrow=2)

    result = parse_files([xlsx_path])
    assert result.report.total_records_detected == 3
    assert result.report.successfully_parsed == 1
    assert result.report.records_requiring_review == 1
    assert result.report.records_rejected == 1
    assert "duplicate_reference_id" in result.report.failure_reasons
    assert "invalid_or_missing_timestamp" in result.report.failure_reasons
    assert "invalid_or_missing_amount" in result.report.failure_reasons


def test_missing_critical_columns_reported(tmp_path: Path) -> None:
    """Verify conservative mapper reports missing required columns instead of guessing."""
    bad_csv = tmp_path / "unrelated.csv"
    bad_csv.write_text("CustomerAge,AccountBalance,PreviousTransactionDate\n30,5000,2024-01-01\n", encoding="utf-8")

    result = parse_files([bad_csv])
    assert result.report.total_records_detected == 0
    assert "missing_required_columns" in result.report.failure_reasons
    assert result.report.file_warnings


def test_structured_pdf_table_extraction() -> None:
    """Verify deterministic table extraction works for structured PDF tables."""
    tables = [
        [
            ["Date", "Particulars", "Ref No", "Debit", "Credit"],
            ["05-09-2025", "UPI/524811223344/ZOMATO/zomato@hdfcbank", "524811223344", "320.00", ""],
            ["06-09-2025", "NEFT SALARY", "NEFT998877", "", "50000.00"],
        ]
    ]
    raw_records = parse_pdf_tables(tables, source_file="bank_table.pdf")
    assert len(raw_records) == 2
    assert raw_records[0].transaction_type == "debit"
    assert raw_records[0].amount == "320.00"
    assert raw_records[1].transaction_type == "credit"
    assert raw_records[1].amount == "50000.00"
