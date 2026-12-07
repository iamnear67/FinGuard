"""Deterministic parser for Google Pay statements (PDF-extracted or flattened text)."""

from __future__ import annotations

import re

from .schema import RawRecord

MONTH_RE = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"

# Matches a transaction boundary date even if immediately preceded by an amount's digits
# (e.g. "₹2609 Jul, 2025" -> splits before "09 Jul, 2025").
TXN_BOUNDARY_RE = re.compile(
    rf"(?:(?<!\d)\d{{1,2}}|\d{{2}})\s*{MONTH_RE},?\s*\d{{4}}"
    rf"(?=\s*(?:,\s*)?\d{{1,2}}:\d{{2}}\s*[AP]M|\s*(?:Paid\s*to|Received\s*from)|\s|$)",
    re.IGNORECASE,
)

DATE_PREFIX_RE = re.compile(
    rf"^(\d{{1,2}})\s*({MONTH_RE}),?\s*(\d{{4}})",
    re.IGNORECASE,
)
TIME_RE = re.compile(r"(\d{1,2}:\d{2}\s*[AP]M)", re.IGNORECASE)
AMOUNT_RE = re.compile(r"(₹|INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)", re.IGNORECASE)
LABELED_UPI_ID_RE = re.compile(r"UPI\s*Transaction\s*ID\s*:?\s*(\d{12})", re.IGNORECASE)
STANDALONE_UPI_ID_RE = re.compile(r"(?<!\d)(\d{12})(?!\d)")
DIRECTION_RE = re.compile(r"^(Paid\s*to|Received\s*from)\s*(.*)$", re.IGNORECASE | re.DOTALL)

# Flattened or multi-line table header markers right before transaction rows begin
TABLE_HEADER_RE = re.compile(
    r"(?:"
    r"Date\s*&\s*Time\s+Type\s*/\s*Party\s+UPI\s+Transaction\s+ID\s+Account\s+Amount"
    r"|Date\s*&\s*time\s+Transaction\s*details\s+Amount"
    r"|Date&time\s+Transactiondetails\s+Amount"
    r")",
    re.IGNORECASE,
)

NOISE_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^Google\s*Pay\s*Transaction\s*Statement$", re.IGNORECASE),
    re.compile(r"^Transaction\s*statement$", re.IGNORECASE),
    re.compile(r"^Account\s*&\s*Summary\s*Details$", re.IGNORECASE),
    re.compile(r"^Transaction\s*statement\s*period\b", re.IGNORECASE),
    re.compile(r"^Statement\s*Period\s*:", re.IGNORECASE),
    re.compile(r"^Total\s*(?:Sent|Received)\s*:", re.IGNORECASE),
    re.compile(r"^Sent\s+Received$", re.IGNORECASE),
    re.compile(r"^\d{1,2}\s+[A-Za-z]{4,9}\s+\d{4}\s*-\s*\d{1,2}\s+[A-Za-z]{4,9}\s+\d{4}\b", re.IGNORECASE),
    re.compile(r"^Date\s*&\s*time\s+Transaction\s*details\s+Amount$", re.IGNORECASE),
    re.compile(r"^Date&time\s+Transactiondetails\s+Amount$", re.IGNORECASE),
    re.compile(r"^Transactions$", re.IGNORECASE),
    re.compile(r"^Note\s*:\s*This\s*statement\s*reflects", re.IGNORECASE),
    re.compile(r"^Self\s*transfer\s*payments\s*are\s*not\s*included", re.IGNORECASE),
    re.compile(r"^received\.\s*Any\s*payments\s*transactions", re.IGNORECASE),
    re.compile(r"^Page\s*\d+\s*of\s*\d+$", re.IGNORECASE),
    re.compile(r"^[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}$"),
    re.compile(r"^\+?\d{10,12},?$"),
)


def is_gpay_statement(text: str) -> bool:
    """Detect whether extracted text is a Google Pay transaction statement."""
    if not text:
        return False
    low = text.lower()
    has_gpay_brand = "google pay" in low or "googlepay" in low
    has_gpay_phrase = (
        "upi transaction id" in low or "upitransactionid" in low
    ) and ("paid to" in low or "paidto" in low or "received from" in low or "receivedfrom" in low)
    has_txn_dates = bool(TXN_BOUNDARY_RE.search(text))
    return (has_gpay_brand and has_txn_dates) or (has_gpay_phrase and has_txn_dates)


def _strip_statement_noise(text: str) -> str:
    """Remove statement-level summaries, personal details, repeating headers, and footers."""
    # Line-level filtering handles multi-page PDF extractions cleanly
    kept_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if any(pat.search(line) for pat in NOISE_LINE_PATTERNS):
            continue
        kept_lines.append(line)

    cleaned = "\n".join(kept_lines)

    # For flattened single-line transcripts (e.g., Gemini-transcribed text),
    # slice after the transaction table header so summary text is excluded.
    header_matches = list(TABLE_HEADER_RE.finditer(cleaned))
    if header_matches and "\n" not in cleaned:
        cleaned = cleaned[header_matches[0].end() :].strip()
    elif "\n" not in cleaned:
        # Even without the full header, strip leading summary up to first transaction boundary
        first_txn = TXN_BOUNDARY_RE.search(cleaned)
        if first_txn:
            cleaned = cleaned[first_txn.start() :].strip()

    # Strip inline footers if flattened
    cleaned = re.sub(
        r"Note\s*:\s*This\s*statement\s*reflects.*?(?=(?:(?<!\d)\d{1,2}|\d{2})\s*"
        + MONTH_RE
        + r"|$)",
        " ",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(r"Page\s*\d+\s*of\s*\d+", " ", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _parse_single_chunk(chunk: str, source_file: str, index: int) -> RawRecord:
    """Parse one split Google Pay transaction chunk into a RawRecord."""
    warnings: list[str] = []
    cleaned_desc = re.sub(r"\s+", " ", chunk).strip()

    # 1. Extract Date from chunk start
    date_match = DATE_PREFIX_RE.match(chunk.strip())
    if not date_match:
        return RawRecord(
            source_file=source_file,
            row_number=index,
            description=cleaned_desc,
            payment_method="UPI",
            status="unknown",
            extraction_warnings=["malformed_gpay_record_missing_date"],
            raw_data={"raw_text": cleaned_desc},
        )

    day_str, mon_str, year_str = date_match.groups()
    date_str = f"{int(day_str):02d} {mon_str.title()}, {year_str}"
    remainder = chunk.strip()[date_match.end() :].lstrip(" ,\n\t")

    # 2. Extract Amount (usually at end of line 1 or end of flattened chunk)
    amount_val: str | None = None
    currency_val: str | None = None
    amount_matches = list(AMOUNT_RE.finditer(remainder))
    if amount_matches:
        amt_m = amount_matches[-1]
        sym = amt_m.group(1).strip().lower()
        currency_val = "INR" if sym in {"₹", "inr", "rs", "rs."} else sym.upper()
        amount_val = amt_m.group(2).replace(",", "")
        remainder = (remainder[: amt_m.start()] + " " + remainder[amt_m.end() :]).strip()
    else:
        warnings.append("missing_amount")

    # 3. Extract Time (either right after date or on line 2)
    time_str: str | None = None
    time_match = TIME_RE.search(remainder)
    if time_match:
        raw_time = re.sub(r"\s+", "", time_match.group(1)).upper()
        # Normalize "05:37PM" -> "05:37 PM"
        time_str = f"{raw_time[:-2]} {raw_time[-2:]}"
        remainder = (remainder[: time_match.start()] + " " + remainder[time_match.end() :]).strip()
    else:
        warnings.append("missing_time")

    timestamp_raw = f"{date_str} {time_str}" if time_str else date_str

    # 4. Extract 12-digit UPI Transaction ID and separate party segment vs bank account segment
    reference_id: str | None = None
    upi_match = LABELED_UPI_ID_RE.search(remainder) or STANDALONE_UPI_ID_RE.search(remainder)
    if upi_match:
        reference_id = upi_match.group(1)
        before_upi = remainder[: upi_match.start()].strip()
        after_upi = remainder[upi_match.end() :].strip()
    else:
        warnings.append("missing_upi_transaction_id")
        # Fallback split by line if multi-line and UPI ID was omitted
        lines = [ln.strip() for ln in remainder.splitlines() if ln.strip()]
        before_upi = lines[0] if lines else remainder
        after_upi = " ".join(lines[1:]) if len(lines) > 1 else ""

    # 5. Extract Direction and Counterparty from before_upi (never from bank account section)
    party_text = re.sub(r"\s+", " ", before_upi).strip(" ,|-\n\t")
    tx_type: str = "unknown"
    counterparty: str | None = None

    dir_match = DIRECTION_RE.match(party_text)
    if dir_match:
        verb = re.sub(r"\s+", "", dir_match.group(1)).lower()
        tx_type = "debit" if verb == "paidto" else "credit"
        counterparty = dir_match.group(2).strip() or None
    else:
        warnings.append("unknown_transaction_direction")
        if party_text:
            counterparty = party_text

    if not counterparty:
        warnings.append("missing_counterparty")

    # 6. Extract Bank Account description (kept in raw_data / description context, never counterparty)
    bank_account = re.sub(r"\s+", " ", after_upi).strip()
    bank_account = re.sub(r"^(?:Paid\s*(?:by|to))\s*", "", bank_account, flags=re.IGNORECASE).strip()

    return RawRecord(
        source_file=source_file,
        row_number=index,
        timestamp=timestamp_raw,
        amount=amount_val,
        currency=currency_val,
        transaction_type=tx_type,
        payment_method="UPI",
        counterparty=counterparty,
        counterparty_id=None,  # GPay PDFs do not disclose counterparty VPAs
        description=cleaned_desc,
        status="unknown",  # Statement does not carry an explicit per-row status field
        reference_id=reference_id,
        extraction_warnings=warnings,
        raw_data={
            "raw_text": cleaned_desc,
            "bank_account": bank_account,
        },
    )


def parse_gpay_text(text: str, source_file: str) -> list[RawRecord]:
    """Split Google Pay statement text by transaction date boundaries and extract records."""
    cleaned = _strip_statement_noise(text)
    if not cleaned:
        return []

    boundaries = [m.start() for m in TXN_BOUNDARY_RE.finditer(cleaned)]
    if not boundaries:
        return []

    records: list[RawRecord] = []
    for idx, start in enumerate(boundaries, start=1):
        end = boundaries[idx] if idx < len(boundaries) else len(cleaned)
        chunk = cleaned[start:end].strip()
        if not chunk:
            continue
        records.append(_parse_single_chunk(chunk, source_file=source_file, index=idx))

    return records
