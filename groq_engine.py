"""Groq API pattern analyzer and 1-call final decision engine for FinGuard."""

from __future__ import annotations

import json
import os
import statistics
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
GROQ_KEY_FILE = ROOT_DIR / "Groq API.txt"
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.environ.get("FINGUARD_GROQ_MODEL", "openai/gpt-oss-20b")


def load_groq_api_key() -> str:
    """Load the Groq API key from Groq API.txt or GROQ_API_KEY without ever logging it."""
    if GROQ_KEY_FILE.exists():
        raw = GROQ_KEY_FILE.read_text(encoding="utf-8", errors="ignore").strip()
        # Handle either bare key or KEY=VALUE format
        for line in raw.splitlines():
            line = line.strip().strip('"').strip("'")
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                line = line.split("=", 1)[1].strip().strip('"').strip("'")
            if line:
                return line
    return os.environ.get("GROQ_API_KEY", "").strip()


def build_user_pattern_profile(transactions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cross-transaction behavioral statistics and sequential patterns across all user txns."""
    if not transactions:
        return {"total_transactions": 0}

    amounts = [float(t.get("amount", 0) or 0) for t in transactions]
    mean_amt = round(statistics.mean(amounts), 2)
    median_amt = round(statistics.median(amounts), 2)
    max_amt = round(max(amounts), 2)
    std_amt = round(statistics.pstdev(amounts), 2) if len(amounts) > 1 else 0.0

    channels = Counter((t.get("payment_method") or "unknown") for t in transactions)
    directions = Counter((t.get("transaction_type") or "unknown") for t in transactions)
    counterparties = Counter((t.get("counterparty") or t.get("counterparty_id") or "unknown") for t in transactions)

    late_night = []
    exact_amount_pairs = []
    amount_buckets: dict[float, list[dict[str, Any]]] = {}

    for t in transactions:
        ts = str(t.get("timestamp") or "")
        for part in ts.split():
            if ":" in part:
                try:
                    hr = int(part.split(":")[0])
                    if 0 <= hr < 5:
                        late_night.append(t.get("transaction_id"))
                except ValueError:
                    pass
                break

        amt_key = round(float(t.get("amount", 0) or 0), 2)
        amount_buckets.setdefault(amt_key, []).append(t)

    for amt_val, group in amount_buckets.items():
        if len(group) >= 2 and amt_val >= 1000:
            exact_amount_pairs.append(
                {
                    "amount": amt_val,
                    "count": len(group),
                    "txn_ids": [g.get("transaction_id") for g in group],
                    "methods": [g.get("payment_method") for g in group],
                    "timestamps": [g.get("timestamp") for g in group],
                }
            )

    spike_txns = [
        {
            "transaction_id": t.get("transaction_id"),
            "amount": t.get("amount"),
            "counterparty": t.get("counterparty"),
            "timestamp": t.get("timestamp"),
        }
        for t in transactions
        if median_amt > 0 and float(t.get("amount", 0) or 0) >= max(median_amt * 5, 25000)
    ]

    return {
        "total_transactions": len(transactions),
        "total_volume": round(sum(amounts), 2),
        "mean_amount": mean_amt,
        "median_amount": median_amt,
        "std_amount": std_amt,
        "max_amount": max_amt,
        "channel_counts": dict(channels),
        "direction_counts": dict(directions),
        "unique_counterparties": len(counterparties),
        "late_night_txn_ids": late_night[:20],
        "exact_amount_repeat_patterns": exact_amount_pairs[:10],
        "high_amount_spikes": spike_txns[:15],
    }


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse JSON object from model output, stripping optional markdown fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _call_groq_json(system_prompt: str, user_prompt: str) -> tuple[dict[str, Any] | None, str | None]:
    """Execute exactly ONE Groq API call expecting a JSON object response."""
    api_key = load_groq_api_key()
    if not api_key:
        return None, "Groq API key not found in Groq API.txt"

    payload = json.dumps(
        {
            "model": GROQ_MODEL,
            "temperature": 0.0,
            "max_tokens": 4096,
            "messages": [
                {"role": "system", "content": system_prompt + " Respond with raw valid JSON only."},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        GROQ_ENDPOINT,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "FinGuard/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_body = json.loads(resp.read().decode("utf-8"))
        content = raw_body["choices"][0]["message"]["content"]
        return _extract_json_object(content), None
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")[:300]
        return None, f"Groq API error {exc.code}: {err_body}"
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return None, f"Groq API error: {exc}"


def _call_groq_text(system_prompt: str, user_prompt: str) -> tuple[str | None, str | None]:
    """Execute exactly ONE Groq API call expecting a plain/markdown text reply."""
    api_key = load_groq_api_key()
    if not api_key:
        return None, "Groq API key not found in Groq API.txt"

    payload = json.dumps(
        {
            "model": GROQ_MODEL,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        GROQ_ENDPOINT,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "FinGuard/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw_body = json.loads(resp.read().decode("utf-8"))
        return raw_body["choices"][0]["message"]["content"], None
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return None, f"Groq API error: {exc}"


def groq_decide_manual_transaction(
    candidate: dict[str, Any],
    user_profile: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Make the final risk decision for 1 manual transaction in 1 Groq API call."""
    system_prompt = (
        "You are FinGuard's final fraud decision engine. "
        "Given the user's historical transaction profile and a single new transaction (with its local ML score), "
        "return ONLY a JSON object with keys: "
        "risk_score (integer 0-100), risk_tier ('LOW'|'MEDIUM'|'HIGH'), "
        "action_status ('APPROVED'|'REVIEW'|'BLOCKED'), "
        "reasons (array of concise strings), pattern_note (string)."
    )
    user_prompt = json.dumps(
        {"user_history_profile": user_profile, "new_transaction": candidate},
        ensure_ascii=False,
    )
    return _call_groq_json(system_prompt, user_prompt)


def groq_decide_dataset_batch(
    rows: list[dict[str, Any]],
    user_profile: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Make final anomaly decisions for an entire uploaded dataset in ONE Groq API call."""
    # Compact representation so even 200+ rows fit comfortably in 1 call
    compact_rows = [
        {
            "id": r["transaction_id"],
            "ts": r["timestamp"],
            "amt": r["amount"],
            "type": r["transaction_type"],
            "method": r["payment_method"],
            "party": r["counterparty"],
            "pid": r["counterparty_id"],
            "score": r["risk_score"],
        }
        for r in rows[:60]
    ]

    system_prompt = (
        "You are FinGuard's batch fraud & pattern decision engine. "
        "Analyze the user's transaction profile and uploaded transactions together. "
        "Identify both clear point anomalies (extreme amounts, late-night hours, scam keywords) "
        "AND hidden cross-transaction pattern anomalies (paired exact-amount transfers/cash-outs, velocity bursts, structuring). "
        "Return ONLY valid JSON with keys: "
        "summary (string), detected_patterns (array of strings), "
        "decisions (array of objects for flagged/anomalous transactions with keys: "
        "transaction_id, risk_score (0-100), risk_tier ('LOW'|'MEDIUM'|'HIGH'), action_status ('APPROVED'|'REVIEW'|'BLOCKED'), "
        "reason (detailed 2-3 sentence explanation citing amount, timing, keywords, or cross-transaction pattern))."
    )
    user_prompt = json.dumps(
        {"user_history_profile": user_profile, "uploaded_transactions": compact_rows},
        ensure_ascii=False,
    )
    return _call_groq_json(system_prompt, user_prompt)


def groq_analyze_all_patterns(
    transactions: list[dict[str, Any]],
    user_profile: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Analyze patterns and anomalies across ALL user transactions in ONE Groq API call."""
    compact = [
        {
            "id": t["transaction_id"],
            "ts": t["timestamp"],
            "amt": t["amount"],
            "type": t["transaction_type"],
            "method": t["payment_method"],
            "party": t["counterparty"],
            "pid": t["counterparty_id"],
            "score": t["risk_score"],
        }
        for t in transactions[:60]
    ]
    system_prompt = (
        "You are FinGuard's behavioral pattern & anomaly auditor. "
        "Analyze ALL of the user's transactions and statistical profile. "
        "Return ONLY a JSON object with keys: "
        "overall_risk_posture ('LOW'|'ELEVATED'|'HIGH'), "
        "executive_summary (string), "
        "patterns_found (array of objects: {title, severity, affected_txn_ids, explanation}), "
        "anomalous_transactions (array of objects: {transaction_id, final_risk_score, final_tier, final_action, "
        "reason (detailed 2-3 sentence justification citing specific amounts, timing, and cross-row patterns)})."
    )
    user_prompt = json.dumps(
        {"user_profile": user_profile, "transactions": compact},
        ensure_ascii=False,
    )
    return _call_groq_json(system_prompt, user_prompt)


def groq_chat_reply(
    question: str,
    transactions: list[dict[str, Any]],
    user_profile: dict[str, Any],
    last_pattern_report: dict[str, Any] | None = None,
) -> tuple[str | None, str | None]:
    """Answer a user safety question in ONE Groq API call grounded in live ledger context."""
    flagged = [t for t in transactions if t.get("risk_score", 0) >= 30][:10]
    system_prompt = (
        "You are FinGuard AI, a concise, helpful financial safety assistant. "
        "Answer using ONLY the provided user transaction context, pattern findings, and general UPI/digital payment safety best practices."
    )
    user_prompt = json.dumps(
        {
            "question": question,
            "user_profile": user_profile,
            "top_flagged_transactions": flagged,
            "latest_pattern_audit": last_pattern_report,
        },
        ensure_ascii=False,
    )
    return _call_groq_text(system_prompt, user_prompt)


def groq_verify_merchant(
    merchant_query: dict[str, Any],
    local_signals: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Verify a merchant/UPI handle in ONE Groq API call using deterministic signals + history."""
    system_prompt = (
        "You are FinGuard's merchant & UPI handle verification engine. "
        "Given the merchant name, UPI ID/merchant ID, optional amount/message, and local history/pattern signals, "
        "return ONLY valid JSON with keys: "
        "trust_score (integer 0-100, higher is safer), "
        "verdict ('VERIFIED'|'CAUTION'|'HIGH_RISK'), "
        "summary (concise string), "
        "red_flags (array of strings), "
        "green_flags (array of strings), "
        "recommendation (clear actionable advice string)."
    )
    user_prompt = json.dumps(
        {"merchant_query": merchant_query, "local_signals": local_signals},
        ensure_ascii=False,
    )
    return _call_groq_json(system_prompt, user_prompt)
