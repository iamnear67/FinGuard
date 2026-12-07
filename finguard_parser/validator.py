"""Validation and parsing report builder for standardised transactions."""

from __future__ import annotations

from .schema import ParsingReport, RawRecord, StandardTransaction, ValidationIssue

REJECTION_REASONS: frozenset[str] = frozenset(
    {
        "invalid_or_missing_timestamp",
        "invalid_or_missing_amount",
        "negative_amount",
        "malformed_gpay_record_missing_date",
        "contradictory_negative_credit_amount",
    }
)


def validate_transactions(
    items: list[tuple[StandardTransaction, RawRecord, list[str]]],
    report: ParsingReport | None = None,
) -> tuple[list[StandardTransaction], ParsingReport]:
    """Validate normalised transactions without silently discarding questionable rows.

    - Rejected records (missing/invalid timestamp or amount) are excluded from the
      clean standardised dataset and recorded in ``report.rejected_items``.
    - Records requiring review (unknown direction, duplicate reference_id, missing
      important fields, or extraction warnings) are retained in the output dataset
      AND logged in ``report.review_items``.
    """
    if report is None:
        report = ParsingReport()

    seen_reference_ids: dict[str, int] = {}
    accepted_transactions: list[StandardTransaction] = []

    for txn, raw, initial_warnings in items:
        report.total_records_detected += 1
        reasons: list[str] = list(dict.fromkeys(initial_warnings))

        if not txn.timestamp and "invalid_or_missing_timestamp" not in reasons:
            reasons.append("invalid_or_missing_timestamp")

        if txn.amount is None and "invalid_or_missing_amount" not in reasons:
            reasons.append("invalid_or_missing_amount")
        elif txn.amount is not None:
            if txn.amount < 0:
                reasons.append("negative_amount")
            elif txn.amount == 0:
                reasons.append("zero_amount")

        if txn.transaction_type == "unknown" and "unknown_transaction_type" not in reasons:
            reasons.append("unknown_transaction_type")

        if not txn.counterparty and not txn.counterparty_id and not txn.description:
            reasons.append("missing_counterparty_and_description")

        if txn.reference_id:
            if txn.reference_id in seen_reference_ids:
                reasons.append("duplicate_reference_id")
            else:
                seen_reference_ids[txn.reference_id] = raw.row_number

        # Deduplicate preserving order
        reasons = list(dict.fromkeys(reasons))
        is_rejected = any(r in REJECTION_REASONS for r in reasons)

        preview = txn.description or str(raw.raw_data)[:200]
        if is_rejected:
            report.records_rejected += 1
            for reason in reasons:
                report.add_reason(reason)
            report.rejected_items.append(
                ValidationIssue(
                    source_file=txn.source_file,
                    row_number=raw.row_number,
                    transaction_id=txn.transaction_id,
                    reference_id=txn.reference_id,
                    outcome="rejected",
                    reasons=reasons,
                    raw_preview=preview,
                )
            )
            continue

        accepted_transactions.append(txn)

        if reasons:
            report.records_requiring_review += 1
            for reason in reasons:
                report.add_reason(reason)
            report.review_items.append(
                ValidationIssue(
                    source_file=txn.source_file,
                    row_number=raw.row_number,
                    transaction_id=txn.transaction_id,
                    reference_id=txn.reference_id,
                    outcome="review",
                    reasons=reasons,
                    raw_preview=preview,
                )
            )
        else:
            report.successfully_parsed += 1

    return accepted_transactions, report
