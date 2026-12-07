"""Generic PDF table/text transaction extraction with optional env-gated AI fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

import pandas as pd

from .csv_parser import dataframe_to_raw_records
from .schema import RawRecord

DATE_LINE_RE = re.compile(
    r"(?P<date>(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9},?\s+\d{4}))"
    r"(?:\s+(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?))?",
    re.IGNORECASE,
)
AMT_TOKEN_RE = re.compile(
    r"(?P<curr>₹|\$|€|£|INR|USD|EUR|GBP|Rs\.?)?\s*(?P<amt>-?[\d,]+\.\d{1,2}|-?[\d,]+)\s*(?P<drcr>\b(?:DR|CR|Debit|Credit)\b)?",
    re.IGNORECASE,
)


def parse_pdf_tables(tables: list[list[list[str | None]]], source_file: str) -> list[RawRecord]:
    """Attempt deterministic extraction from structured PDF tables via column mapping."""
    all_records: list[RawRecord] = []
    row_offset = 1

    for table in tables:
        cleaned_rows = [
            [cell.strip() if isinstance(cell, str) else "" for cell in row]
            for row in table
            if row and any(isinstance(c, str) and c.strip() for c in row)
        ]
        if len(cleaned_rows) < 2:
            continue

        # Locate header row within the first 5 rows of the table
        for hdr_idx in range(min(5, len(cleaned_rows))):
            headers = cleaned_rows[hdr_idx]
            body = cleaned_rows[hdr_idx + 1 :]
            if not body:
                continue
            # Pad/trim rows to match header width
            width = len(headers)
            norm_body = [r[:width] + [""] * max(0, width - len(r)) for r in body]
            df = pd.DataFrame(norm_body, columns=headers)
            recs, col_map = dataframe_to_raw_records(
                df, source_file=source_file, start_row=row_offset
            )
            if col_map.is_viable and recs:
                all_records.extend(recs)
                row_offset += len(recs)
                break

    return all_records


def parse_generic_text(text: str, source_file: str) -> list[RawRecord]:
    """Conservative line-by-line heuristic parser for unfamiliar non-GPay statement text."""
    records: list[RawRecord] = []
    idx = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        date_m = DATE_LINE_RE.search(line)
        if not date_m:
            continue

        after_date = line[date_m.end() :].strip()
        if not after_date:
            continue

        # Look for monetary amounts containing a currency symbol or explicit decimal
        amt_candidates = [
            m
            for m in AMT_TOKEN_RE.finditer(after_date)
            if m.group("curr") or "." in m.group("amt")
        ]
        if not amt_candidates:
            continue

        amt_m = amt_candidates[-1]
        idx += 1

        ts_raw = date_m.group("date")
        if date_m.group("time"):
            ts_raw = f"{ts_raw} {date_m.group('time')}"

        curr_raw = (amt_m.group("curr") or "").strip()
        amt_raw = amt_m.group("amt").replace(",", "")
        drcr = (amt_m.group("drcr") or "").strip().lower()

        tx_type = "unknown"
        if drcr in {"dr", "debit"} or amt_raw.startswith("-"):
            tx_type = "debit"
        elif drcr in {"cr", "credit"}:
            tx_type = "credit"

        desc_part = after_date[: amt_m.start()].strip(" -|\t")
        records.append(
            RawRecord(
                source_file=source_file,
                row_number=idx,
                timestamp=ts_raw,
                amount=amt_raw.lstrip("-"),
                currency=curr_raw or None,
                transaction_type=tx_type,
                payment_method=None,
                counterparty=None,
                counterparty_id=None,
                description=desc_part or line,
                status="unknown",
                reference_id=None,
                extraction_warnings=["generic_text_extraction_review"],
                raw_data={"raw_text": line},
            )
        )

    return records


def ai_extract_transactions_from_text(
    text: str, source_file: str
) -> tuple[list[RawRecord], str | None]:
    """Optional Gemini-assisted fallback for unfamiliar PDF layouts.

    Only runs when GEMINI_API_KEY is set in the environment and deterministic
    extraction returned zero records. Sends extracted text (never raw PDF bytes),
    requires structured JSON, and leaves unextracted fields empty.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return [], None

    model = os.environ.get("FINGUARD_GEMINI_MODEL", "gemini-2.5-flash").strip()
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )

    prompt = (
        "Extract individual financial transactions from the statement text below. "
        "Return ONLY a JSON array of objects with keys: "
        "timestamp, amount, currency, transaction_type (debit/credit/unknown), "
        "payment_method, counterparty, counterparty_id, description, status, reference_id. "
        "Ignore account summaries, totals, and personal headers. "
        "If a field is not explicitly present, set it to null. Never invent values.\n\n"
        f"TEXT:\n{text[:30000]}"
    )

    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return [], f"ai_fallback_failed: {exc}"

    try:
        raw_json_text = body["candidates"][0]["content"]["parts"][0]["text"]
        items: Any = json.loads(raw_json_text)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        return [], f"ai_fallback_invalid_response: {exc}"

    if not isinstance(items, list):
        return [], "ai_fallback_non_list_output"

    records: list[RawRecord] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        records.append(
            RawRecord(
                source_file=source_file,
                row_number=idx,
                timestamp=item.get("timestamp"),
                amount=item.get("amount"),
                currency=item.get("currency"),
                transaction_type=item.get("transaction_type"),
                payment_method=item.get("payment_method"),
                counterparty=item.get("counterparty"),
                counterparty_id=item.get("counterparty_id"),
                description=item.get("description"),
                status=item.get("status"),
                reference_id=item.get("reference_id"),
                extraction_warnings=["ai_assisted_extraction_review"],
                raw_data={"ai_item": item},
            )
        )

    return records, None
