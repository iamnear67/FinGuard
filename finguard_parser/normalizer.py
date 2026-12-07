"""Data normalisation from RawRecord into StandardTransaction."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

from dateutil import parser as date_parser

from .schema import RawRecord, StandardTransaction

CURRENCY_SYMBOLS: dict[str, str] = {
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
}

DEBIT_TOKENS: frozenset[str] = frozenset(
    {"debit", "dr", "d", "paid", "paid to", "withdrawal", "sent", "outflow"}
)
CREDIT_TOKENS: frozenset[str] = frozenset(
    {"credit", "cr", "c", "received", "received from", "deposit", "refund", "inflow"}
)

COMPLETED_TOKENS: frozenset[str] = frozenset(
    {"completed", "complete", "success", "successful", "settled", "posted", "done", "paid"}
)
PENDING_TOKENS: frozenset[str] = frozenset(
    {"pending", "processing", "in progress", "initiated", "queued"}
)
FAILED_TOKENS: frozenset[str] = frozenset(
    {"failed", "fail", "declined", "rejected", "cancelled", "canceled", "reversed", "error"}
)

UPI_NARRATION_RE = re.compile(
    r"^UPI/(\d{6,16})/([^/]+)/([A-Za-z0-9._-]+@[A-Za-z0-9.-]+)$",
    re.IGNORECASE,
)
ISO_DATE_PREFIX_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}\b")
HAS_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?\b", re.IGNORECASE)


def normalize_timestamp(raw_ts: str | None) -> tuple[str, bool]:
    """Parse and format a timestamp into ISO-like string; return (formatted, is_valid)."""
    if not raw_ts or not str(raw_ts).strip():
        return "", False

    text = re.sub(r"\s+", " ", str(raw_ts).strip())
    # Reject bare numbers that dateutil might misinterpret as day/year
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return "", False

    dayfirst = not bool(ISO_DATE_PREFIX_RE.match(text))
    try:
        dt: datetime = date_parser.parse(text, dayfirst=dayfirst, fuzzy=False)
    except (ValueError, TypeError, OverflowError):
        return "", False

    if dt.year < 1970 or dt.year > 2100:
        return "", False

    if HAS_TIME_RE.search(text):
        return dt.strftime("%Y-%m-%d %H:%M:%S"), True
    return dt.strftime("%Y-%m-%d"), True


def normalize_currency(raw_curr: str | None) -> str:
    """Normalize currency symbols/codes conservatively; return empty string if unknown."""
    if not raw_curr:
        return ""
    cleaned = str(raw_curr).strip()
    low = cleaned.lower()
    if low in CURRENCY_SYMBOLS:
        return CURRENCY_SYMBOLS[low]
    if re.fullmatch(r"[A-Za-z]{3}", cleaned):
        return cleaned.upper()
    return ""


def normalize_amount_and_currency(
    raw_amt: Any, raw_curr: str | None
) -> tuple[float | None, str, bool]:
    """Parse numeric amount and extract any inline currency or accounting sign.

    Returns:
        (amount, currency, was_explicitly_negative)
    """
    currency = normalize_currency(raw_curr)
    if raw_amt is None:
        return None, currency, False

    if isinstance(raw_amt, (int, float)):
        val = float(raw_amt)
        if math.isnan(val) or math.isinf(val):
            return None, currency, False
        return (abs(round(val, 2)), currency, True) if val < 0 else (round(val, 2), currency, False)

    text = str(raw_amt).strip()
    if not text:
        return None, currency, False

    was_negative = False
    if text.startswith("(") and text.endswith(")"):
        was_negative = True
        text = text[1:-1].strip()

    # Extract leading/trailing currency tokens
    for sym, code in CURRENCY_SYMBOLS.items():
        if sym in text.lower():
            if not currency:
                currency = code
            text = re.sub(re.escape(sym), "", text, flags=re.IGNORECASE).strip()

    text = text.replace(",", "").replace(" ", "")
    if text.startswith("-"):
        was_negative = True
        text = text[1:]
    elif text.startswith("+"):
        text = text[1:]

    if not re.fullmatch(r"\d+(?:\.\d+)?", text):
        return None, currency, was_negative

    try:
        val = float(text)
    except ValueError:
        return None, currency, was_negative

    if math.isnan(val) or math.isinf(val):
        return None, currency, was_negative

    return round(val, 2), currency, was_negative


def normalize_transaction_type(raw_type: str | None, negative_amt: bool = False) -> str:
    """Normalize transaction direction to 'debit', 'credit', or 'unknown'."""
    if raw_type:
        token = re.sub(r"\s+", " ", str(raw_type).strip().lower())
        if token in DEBIT_TOKENS:
            return "debit"
        if token in CREDIT_TOKENS:
            return "credit"
    if negative_amt and not raw_type:
        return "debit"
    return "unknown"


def normalize_status(raw_status: str | None) -> str:
    """Normalize transaction status without fabricating missing statuses."""
    if not raw_status:
        return "unknown"
    token = re.sub(r"\s+", " ", str(raw_status).strip().lower())
    if token in COMPLETED_TOKENS:
        return "completed"
    if token in PENDING_TOKENS:
        return "pending"
    if token in FAILED_TOKENS:
        return "failed"
    return "unknown"


def normalize_payment_method(raw_method: str | None) -> str:
    """Normalize payment method labels consistently."""
    if not raw_method:
        return ""
    cleaned = re.sub(r"\s+", " ", str(raw_method).strip())
    low = cleaned.lower()
    if low in {"upi", "gpay", "google pay", "phonepe", "paytm"}:
        return "UPI"
    if low in {"neft", "imps", "rtgs", "bank transfer", "wire", "ach"}:
        return "bank transfer"
    if low in {"card", "credit card", "debit card", "cc", "dc"}:
        return "card"
    if low in {"atm", "pos"}:
        return low.upper()
    if low in {"online", "branch", "wallet", "cash", "cheque", "check"}:
        return low
    return cleaned


def normalize_record(raw: RawRecord, transaction_id: str) -> tuple[StandardTransaction, list[str]]:
    """Convert a RawRecord into a StandardTransaction and list any normalisation warnings."""
    norm_warnings = list(raw.extraction_warnings)

    timestamp, ts_valid = normalize_timestamp(raw.timestamp)
    if not ts_valid:
        norm_warnings.append("invalid_or_missing_timestamp")

    amount, currency, was_negative = normalize_amount_and_currency(raw.amount, raw.currency)
    if amount is None:
        norm_warnings.append("invalid_or_missing_amount")
    elif was_negative and raw.transaction_type and normalize_transaction_type(raw.transaction_type) == "credit":
        norm_warnings.append("contradictory_negative_credit_amount")

    tx_type = normalize_transaction_type(raw.transaction_type, negative_amt=was_negative)
    payment_method = normalize_payment_method(raw.payment_method)
    counterparty = (raw.counterparty or "").strip()
    counterparty_id = (raw.counterparty_id or "").strip()
    description = (raw.description or "").strip()
    reference_id = (raw.reference_id or "").strip()
    status = normalize_status(raw.status)

    # Enrich only from deterministic structured UPI/bank narration strings
    if description:
        upi_m = UPI_NARRATION_RE.match(description)
        if upi_m:
            upi_ref, upi_party, upi_vpa = upi_m.groups()
            if not payment_method:
                payment_method = "UPI"
            if not counterparty:
                counterparty = upi_party.strip()
            if not counterparty_id:
                counterparty_id = upi_vpa.strip()
            if not reference_id:
                reference_id = upi_ref.strip()
        elif not payment_method and re.match(r"^(?:NEFT|IMPS|RTGS)\b", description, re.IGNORECASE):
            payment_method = "bank transfer"

    txn = StandardTransaction(
        transaction_id=transaction_id,
        timestamp=timestamp,
        amount=amount,
        currency=currency,
        transaction_type=tx_type,
        payment_method=payment_method,
        counterparty=counterparty,
        counterparty_id=counterparty_id,
        description=description,
        status=status,
        reference_id=reference_id,
        source_file=raw.source_file,
    )
    return txn, norm_warnings
