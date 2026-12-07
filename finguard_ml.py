"""Shared ML feature engineering and hybrid risk scoring for FinGuard."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "amount",
    "log_amount",
    "is_round_amount",
    "is_high_amount",
    "is_debit",
    "is_credit",
    "method_bank_transfer",
    "method_cash_out",
    "method_cash_in",
    "method_payment",
    "method_debit",
    "method_upi",
    "dest_is_customer",
    "dest_is_merchant",
)


def extract_features_df(df: pd.DataFrame) -> np.ndarray:
    """Extract deterministic numeric feature matrix from a FinGuard-standardised DataFrame."""
    amt = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    amt_pos = np.maximum(amt, 0.0)
    log_amt = np.log1p(amt_pos).astype(np.float32)
    is_round = ((amt_pos >= 1000.0) & (np.mod(amt_pos, 1000.0) == 0.0)).astype(np.float32)
    is_high = (amt_pos >= 200000.0).astype(np.float32)

    tx_type = df["transaction_type"].fillna("").astype(str).str.strip().str.lower()
    is_debit = (tx_type == "debit").astype(np.float32).to_numpy()
    is_credit = (tx_type == "credit").astype(np.float32).to_numpy()

    method = df["payment_method"].fillna("").astype(str).str.strip().str.lower()
    m_bank = (method == "bank transfer").astype(np.float32).to_numpy()
    m_cash_out = (method == "cash_out").astype(np.float32).to_numpy()
    m_cash_in = (method == "cash_in").astype(np.float32).to_numpy()
    m_payment = (method == "payment").astype(np.float32).to_numpy()
    m_debit = (method == "debit").astype(np.float32).to_numpy()
    m_upi = (method == "upi").astype(np.float32).to_numpy()

    cid = df["counterparty_id"].fillna("").astype(str).str.strip().str.upper()
    dest_c = cid.str.startswith("C").astype(np.float32).to_numpy()
    dest_m = cid.str.startswith("M").astype(np.float32).to_numpy()

    return np.column_stack(
        [
            amt_pos,
            log_amt,
            is_round,
            is_high,
            is_debit,
            is_credit,
            m_bank,
            m_cash_out,
            m_cash_in,
            m_payment,
            m_debit,
            m_upi,
            dest_c,
            dest_m,
        ]
    )


def score_single_transaction(
    model,
    *,
    amount: float,
    transaction_type: str = "debit",
    payment_method: str = "UPI",
    counterparty: str = "",
    counterparty_id: str = "",
    description: str = "",
    timestamp: str = "",
    is_new_device: bool = False,
    is_new_payee: bool = False,
) -> dict:
    """Combine ML probability with explainable behavioral guardrails into a 0-100 risk score."""
    row_df = pd.DataFrame(
        [
            {
                "amount": amount,
                "transaction_type": transaction_type,
                "payment_method": payment_method,
                "counterparty_id": counterparty_id,
            }
        ]
    )
    X = extract_features_df(row_df)
    ml_prob = float(model.predict_proba(X)[0, 1])

    # Convert ML probability to base 0-100 score (capped at 75 so behavioral rules can contribute)
    base_score = min(75.0, ml_prob * 75.0)
    reasons: list[str] = []

    if ml_prob >= 0.65:
        reasons.append(f"ML model flagged high fraud probability ({ml_prob:.1%})")
    elif ml_prob >= 0.30:
        reasons.append(f"ML model detected elevated anomaly pattern ({ml_prob:.1%})")

    # Behavioral & UPI-specific guardrails
    bonus = 0.0
    combined_text = f"{counterparty} {counterparty_id} {description}".lower()

    suspicious_keywords = ("kyc", "refund", "lottery", "prize", "urgent", "verify", "reward", "cashback-claim")
    matched_kw = [kw for kw in suspicious_keywords if kw in combined_text]
    if matched_kw:
        bonus += 28.0
        reasons.append(f"+28: Suspicious social-engineering keyword ({', '.join(matched_kw)})")

    if amount >= 50000 and transaction_type.lower() == "debit":
        bonus += 18.0
        reasons.append(f"+18: High-value outflow ({amount:,.2f})")
    elif amount >= 10000 and amount % 1000 == 0 and transaction_type.lower() == "debit":
        bonus += 10.0
        reasons.append("+10: Round-figure high transfer")

    if is_new_device:
        bonus += 15.0
        reasons.append("+15: Unrecognized / new device")

    if is_new_payee:
        bonus += 12.0
        reasons.append("+12: First-time recipient / counterparty")

    if timestamp:
        # Check late-night window (00:00 - 04:59)
        for part in str(timestamp).split():
            if ":" in part:
                try:
                    hour = int(part.split(":")[0])
                    if 0 <= hour < 5:
                        bonus += 14.0
                        reasons.append(f"+14: Unusual late-night hour ({hour:02d}:00)")
                except ValueError:
                    pass
                break

    risk_score = int(round(min(100.0, max(0.0, base_score + bonus))))
    if not reasons:
        reasons.append("Normal transaction pattern within expected baseline")

    if risk_score >= 70:
        risk_tier = "HIGH"
    elif risk_score >= 30:
        risk_tier = "MEDIUM"
    else:
        risk_tier = "LOW"

    return {
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "ml_probability": round(ml_prob, 4),
        "reasons": reasons,
    }
