"""Conservative alias-based column mapping for tabular transaction files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CURRENCY_HEADER_TOKENS: dict[str, str] = {
    "inr": "INR",
    "rs": "INR",
    "₹": "INR",
    "usd": "USD",
    "$": "USD",
    "eur": "EUR",
    "€": "EUR",
    "gbp": "GBP",
    "£": "GBP",
}

# Ordered by priority within each canonical field.
# All aliases are compared after conservative header normalization.
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": (
        "timestamp",
        "transaction timestamp",
        "transaction date",
        "transaction datetime",
        "txn date",
        "txn datetime",
        "trans date",
        "date and time",
        "date time",
        "datetime",
        "date",
        "value date",
        "posting date",
    ),
    "amount": (
        "amount",
        "transaction amount",
        "txn amount",
        "trans amount",
        "value",
        "transaction value",
        "amt",
        "net amount",
    ),
    "debit_amount": (
        "debit",
        "debit amount",
        "withdrawal",
        "withdrawal amt",
        "withdrawal amount",
        "dr",
        "paid",
    ),
    "credit_amount": (
        "credit",
        "credit amount",
        "deposit",
        "deposit amt",
        "deposit amount",
        "cr",
        "received",
    ),
    "currency": (
        "currency",
        "currency code",
        "curr",
        "ccy",
    ),
    "transaction_type": (
        "transaction type",
        "txn type",
        "trans type",
        "type",
        "dr cr",
        "debit credit",
        "direction",
    ),
    "payment_method": (
        "payment method",
        "payment mode",
        "mode",
        "method",
        "channel",
        "payment channel",
        "instrument",
    ),
    "counterparty": (
        "counterparty",
        "payee",
        "payee name",
        "recipient",
        "recipient name",
        "merchant",
        "merchant name",
        "party",
        "beneficiary",
        "beneficiary name",
        "to from",
    ),
    "counterparty_id": (
        "counterparty id",
        "payee id",
        "payee upi id",
        "recipient id",
        "merchant id",
        "beneficiary id",
        "vpa",
        "counterparty upi id",
    ),
    "description": (
        "description",
        "transaction description",
        "transaction details",
        "narration",
        "particulars",
        "remarks",
        "details",
        "memo",
    ),
    "status": (
        "status",
        "transaction status",
        "txn status",
        "state",
    ),
    "reference_id": (
        "reference id",
        "reference number",
        "reference no",
        "ref id",
        "ref no",
        "ref number",
        "upi transaction id",
        "upi id",
        "upi ref",
        "utr",
        "utr number",
        "transaction id",
        "txn id",
        "trans id",
    ),
}


@dataclass
class ColumnMappingResult:
    """Result of mapping source columns to the standard FinGuard schema."""

    mapping: dict[str, str]  # canonical_field -> original_column_name
    currency_hint: str | None = None
    missing_critical: list[str] = field(default_factory=list)
    unmapped_columns: list[str] = field(default_factory=list)

    @property
    def is_viable(self) -> bool:
        """True if at least timestamp and an amount source were identified."""
        has_amount = "amount" in self.mapping or (
            "debit_amount" in self.mapping or "credit_amount" in self.mapping
        )
        return "timestamp" in self.mapping and has_amount


def normalize_header(header: str) -> tuple[str, str | None]:
    """Normalize a column header conservatively and extract an optional currency hint."""
    raw = str(header).strip()
    currency_hint: str | None = None

    # Detect currency inside parentheses or trailing unit, e.g. "Amount (INR)"
    for match in re.findall(r"\(([^)]+)\)", raw):
        token = match.strip().lower().rstrip(".")
        if token in CURRENCY_HEADER_TOKENS:
            currency_hint = CURRENCY_HEADER_TOKENS[token]

    without_parens = re.sub(r"\([^)]*\)", " ", raw)
    # Split camelCase / PascalCase boundaries e.g. TransactionDate -> Transaction Date
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", without_parens)
    spaced = re.sub(r"[^a-zA-Z0-9]+", " ", spaced).strip().lower()
    spaced = re.sub(r"\s+", " ", spaced)
    return spaced, currency_hint


def map_columns(columns: list[str]) -> ColumnMappingResult:
    """Map source column names to canonical schema fields using exact conservative aliases."""
    normalized_cols: list[tuple[str, str, str | None]] = []
    for col in columns:
        norm, c_hint = normalize_header(col)
        normalized_cols.append((col, norm, c_hint))

    mapping: dict[str, str] = {}
    used_source_cols: set[str] = set()
    currency_hint: str | None = None

    for canonical_field, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            matched_col = None
            matched_hint = None
            for orig_col, norm, c_hint in normalized_cols:
                if orig_col in used_source_cols:
                    continue
                if norm == alias:
                    matched_col = orig_col
                    matched_hint = c_hint
                    break
            if matched_col is not None:
                mapping[canonical_field] = matched_col
                used_source_cols.add(matched_col)
                if canonical_field in ("amount", "debit_amount", "credit_amount") and matched_hint:
                    currency_hint = currency_hint or matched_hint
                break

    missing_critical: list[str] = []
    if "timestamp" not in mapping:
        missing_critical.append("timestamp")
    if (
        "amount" not in mapping
        and "debit_amount" not in mapping
        and "credit_amount" not in mapping
    ):
        missing_critical.append("amount")

    unmapped = [col for col in columns if col not in used_source_cols]
    return ColumnMappingResult(
        mapping=mapping,
        currency_hint=currency_hint,
        missing_critical=missing_critical,
        unmapped_columns=unmapped,
    )
