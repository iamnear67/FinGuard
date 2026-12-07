"""Standard schema definitions and data containers for FinGuard transaction parsing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

STANDARD_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "timestamp",
    "amount",
    "currency",
    "transaction_type",
    "payment_method",
    "counterparty",
    "counterparty_id",
    "description",
    "status",
    "reference_id",
    "source_file",
)

VALID_TRANSACTION_TYPES: frozenset[str] = frozenset({"debit", "credit", "unknown"})
VALID_STATUSES: frozenset[str] = frozenset({"completed", "pending", "failed", "unknown"})


@dataclass
class RawRecord:
    """Intermediate record emitted by format-specific extractors before normalization."""

    source_file: str
    row_number: int
    timestamp: str | None = None
    amount: Any = None
    currency: str | None = None
    transaction_type: str | None = None
    payment_method: str | None = None
    counterparty: str | None = None
    counterparty_id: str | None = None
    description: str | None = None
    status: str | None = None
    reference_id: str | None = None
    extraction_warnings: list[str] = field(default_factory=list)
    raw_data: dict[str, Any] = field(default_factory=dict)


@dataclass
class StandardTransaction:
    """Standardised output record matching the FinGuard 12-column schema."""

    transaction_id: str
    timestamp: str
    amount: float | None
    currency: str
    transaction_type: str
    payment_method: str
    counterparty: str
    counterparty_id: str
    description: str
    status: str
    reference_id: str
    source_file: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to an ordered dictionary matching STANDARD_COLUMNS."""
        return {
            "transaction_id": self.transaction_id,
            "timestamp": self.timestamp,
            "amount": self.amount if self.amount is not None else "",
            "currency": self.currency,
            "transaction_type": self.transaction_type,
            "payment_method": self.payment_method,
            "counterparty": self.counterparty,
            "counterparty_id": self.counterparty_id,
            "description": self.description,
            "status": self.status,
            "reference_id": self.reference_id,
            "source_file": self.source_file,
        }


@dataclass
class ValidationIssue:
    """Detailed validation record for a flagged or rejected transaction."""

    source_file: str
    row_number: int
    transaction_id: str
    reference_id: str
    outcome: str  # "review" or "rejected"
    reasons: list[str]
    raw_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsingReport:
    """Audit report summarising ingestion, validation, and failure reasons."""

    source_files: list[str] = field(default_factory=list)
    total_records_detected: int = 0
    successfully_parsed: int = 0
    records_requiring_review: int = 0
    records_rejected: int = 0
    failure_reasons: dict[str, int] = field(default_factory=dict)
    file_warnings: list[dict[str, Any]] = field(default_factory=list)
    review_items: list[ValidationIssue] = field(default_factory=list)
    rejected_items: list[ValidationIssue] = field(default_factory=list)

    def add_reason(self, reason: str) -> None:
        self.failure_reasons[reason] = self.failure_reasons.get(reason, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_files": self.source_files,
            "total_records_detected": self.total_records_detected,
            "successfully_parsed": self.successfully_parsed,
            "records_requiring_review": self.records_requiring_review,
            "records_rejected": self.records_rejected,
            "failure_reasons": dict(sorted(self.failure_reasons.items())),
            "file_warnings": self.file_warnings,
            "review_items": [item.to_dict() for item in self.review_items],
            "rejected_items": [item.to_dict() for item in self.rejected_items],
        }
