"""FinGuard FastAPI backend serving ML scoring, 1-call Groq decisions, auth history, and frontend."""

from __future__ import annotations

import random
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from auth_db import (
    authenticate_user,
    create_user,
    get_user_by_token,
    init_db,
    load_user_history,
    revoke_token,
    save_user_alert,
    save_user_pattern_report,
    save_user_transaction,
    update_user_alert_resolution,
)
from finguard_ml import score_single_transaction
from finguard_parser import parse_files
from groq_engine import (
    build_user_pattern_profile,
    groq_analyze_all_patterns,
    groq_chat_reply,
    groq_decide_dataset_batch,
    groq_decide_manual_transaction,
    groq_verify_merchant,
    load_groq_api_key,
)

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "finguard_fraud_model.joblib"
FRONTEND_PATH = ROOT_DIR / "frontend.html"

app = FastAPI(title="FinGuard – Intelligent Financial Fraud Detection", version="1.2.0")

MODEL_BUNDLE: dict[str, Any] = {}
# Ephemeral guest state (resets to 0 on browser refresh when not logged in)
GUEST_TRANSACTIONS: list[dict[str, Any]] = []
GUEST_ALERTS: list[dict[str, Any]] = []
GUEST_PATTERN_REPORT: dict[str, Any] | None = None
GROQ_CALL_COUNT: int = 0


def _load_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Trained model not found at {MODEL_PATH}. Run train_model.py first.")
    return joblib.load(MODEL_PATH)


def _extract_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


def _current_user(authorization: str | None) -> dict[str, Any] | None:
    return get_user_by_token(_extract_token(authorization))


def _get_state_for_user(user: dict[str, Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    if user:
        return load_user_history(user["id"])
    return GUEST_TRANSACTIONS, GUEST_ALERTS, GUEST_PATTERN_REPORT


def _persist_record_and_alert(record: dict[str, Any], user: dict[str, Any] | None) -> None:
    alert_obj = None
    if record["risk_score"] >= 30:
        alert_obj = {
            "alert_id": f"ALT-{uuid.uuid4().hex[:6].upper()}",
            "transaction_id": record["transaction_id"],
            "timestamp": record["timestamp"],
            "counterparty": record["counterparty"],
            "amount": record["amount"],
            "currency": record["currency"],
            "payment_method": record["payment_method"],
            "risk_score": record["risk_score"],
            "risk_tier": record["risk_tier"],
            "reasons": record["reasons"],
            "resolution": "OPEN" if record["action_status"] != "BLOCKED" else "BLOCKED",
        }

    if user:
        save_user_transaction(user["id"], record)
        if alert_obj:
            save_user_alert(user["id"], alert_obj)
        return

    GUEST_TRANSACTIONS.insert(0, record)
    if alert_obj:
        for existing in GUEST_ALERTS:
            if existing["transaction_id"] == record["transaction_id"]:
                existing.update(alert_obj)
                return
        GUEST_ALERTS.insert(0, alert_obj)


def _score_and_wrap(
    *,
    txn_id: str,
    timestamp: str,
    amount: float,
    currency: str,
    transaction_type: str,
    payment_method: str,
    counterparty: str,
    counterparty_id: str,
    description: str,
    status: str,
    reference_id: str,
    source_file: str,
    is_new_device: bool = False,
    is_new_payee: bool = False,
) -> dict[str, Any]:
    model = MODEL_BUNDLE["model"]
    scored = score_single_transaction(
        model,
        amount=amount,
        transaction_type=transaction_type,
        payment_method=payment_method,
        counterparty=counterparty,
        counterparty_id=counterparty_id,
        description=description,
        timestamp=timestamp,
        is_new_device=is_new_device,
        is_new_payee=is_new_payee,
    )

    risk_score = scored["risk_score"]
    risk_tier = scored["risk_tier"]
    action_status = "BLOCKED" if risk_tier == "HIGH" else ("REVIEW" if risk_tier == "MEDIUM" else "APPROVED")

    return {
        "transaction_id": txn_id,
        "timestamp": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "amount": round(float(amount), 2),
        "currency": currency or "INR",
        "transaction_type": transaction_type,
        "payment_method": payment_method or "UPI",
        "counterparty": counterparty or counterparty_id or "Unknown Counterparty",
        "counterparty_id": counterparty_id,
        "description": description,
        "status": status,
        "reference_id": reference_id,
        "source_file": source_file,
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "ml_probability": scored["ml_probability"],
        "reasons": scored["reasons"],
        "action_status": action_status,
        "decision_source": "local_ml",
    }


@app.on_event("startup")
def on_startup() -> None:
    global MODEL_BUNDLE
    init_db()
    MODEL_BUNDLE = _load_model()
    GUEST_TRANSACTIONS.clear()
    GUEST_ALERTS.clear()


class SignupRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class AnalyzeRequest(BaseModel):
    amount: float
    transaction_type: str = "debit"
    payment_method: str = "UPI"
    counterparty: str = ""
    counterparty_id: str = ""
    description: str = ""
    timestamp: str = ""
    currency: str = "INR"
    is_new_device: bool = False
    is_new_payee: bool = False


class AlertActionRequest(BaseModel):
    resolution: str


class ChatRequest(BaseModel):
    message: str


class MerchantVerifyRequest(BaseModel):
    merchant_name: str = ""
    counterparty_id: str = ""
    amount: float | None = None
    context: str = ""


@app.get("/", response_class=HTMLResponse)
def serve_frontend() -> FileResponse:
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="frontend.html not found")
    return FileResponse(FRONTEND_PATH)


@app.post("/api/auth/signup")
def signup(req: SignupRequest) -> dict[str, Any]:
    global GUEST_PATTERN_REPORT
    data, err = create_user(req.name, req.email, req.password)
    if err or not data:
        raise HTTPException(status_code=400, detail=err or "Signup failed")

    # Migrate any active guest session transactions/alerts into the new account
    user_id = data["user"]["id"]
    for rec in reversed(GUEST_TRANSACTIONS):
        save_user_transaction(user_id, rec)
    for al in reversed(GUEST_ALERTS):
        save_user_alert(user_id, al)
    if GUEST_PATTERN_REPORT:
        save_user_pattern_report(user_id, GUEST_PATTERN_REPORT)

    GUEST_TRANSACTIONS.clear()
    GUEST_ALERTS.clear()
    GUEST_PATTERN_REPORT = None
    return data


@app.post("/api/auth/login")
def login(req: LoginRequest) -> dict[str, Any]:
    data, err = authenticate_user(req.email, req.password)
    if err or not data:
        raise HTTPException(status_code=401, detail=err or "Login failed")
    return data


@app.post("/api/auth/logout")
def logout(authorization: str | None = Header(default=None)) -> dict[str, str]:
    revoke_token(_extract_token(authorization))
    return {"status": "logged_out"}


@app.get("/api/auth/me")
def get_me(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    user = _current_user(authorization)
    return {"user": user}


@app.post("/api/reset")
def reset_session(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Reset ephemeral guest state so guest refresh starts at 0. Logged-in history is preserved."""
    global GUEST_PATTERN_REPORT
    user = _current_user(authorization)
    if user:
        txns, alerts, _ = load_user_history(user["id"])
        return {"status": "authenticated_preserved", "total_transactions": len(txns), "open_alerts": len(alerts)}

    GUEST_TRANSACTIONS.clear()
    GUEST_ALERTS.clear()
    GUEST_PATTERN_REPORT = None
    return {"status": "reset", "total_transactions": 0, "open_alerts": 0}


@app.get("/api/health")
def get_health(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    user = _current_user(authorization)
    txns, alerts, _ = _get_state_for_user(user)
    return {
        "status": "active",
        "model_type": MODEL_BUNDLE.get("metrics", {}).get("model_type", "HistGradientBoostingClassifier"),
        "groq_configured": bool(load_groq_api_key()),
        "total_groq_calls": GROQ_CALL_COUNT,
        "test_metrics": MODEL_BUNDLE.get("metrics", {}).get("test_metrics", {}),
        "total_transactions": len(txns),
        "open_alerts": sum(1 for a in alerts if a["resolution"] == "OPEN"),
        "user": user,
    }


@app.get("/api/transactions")
def list_transactions(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    user = _current_user(authorization)
    txns, alerts, pat_rep = _get_state_for_user(user)

    total_volume = sum(t["amount"] for t in txns)
    high_risk = [t for t in txns if t["risk_tier"] == "HIGH"]
    med_risk = [t for t in txns if t["risk_tier"] == "MEDIUM"]
    low_risk = [t for t in txns if t["risk_tier"] == "LOW"]
    blocked = [t for t in txns if t["action_status"] == "BLOCKED"]
    avg_risk = round(sum(t["risk_score"] for t in txns) / len(txns), 1) if txns else 0.0
    prevented_loss = sum(t["amount"] for t in blocked)

    channels: dict[str, int] = {}
    for t in txns:
        if t["risk_score"] >= 30:
            ch = t["payment_method"] or "Other"
            channels[ch] = channels.get(ch, 0) + 1

    return {
        "user": user,
        "kpis": {
            "total_volume": round(total_volume, 2),
            "total_count": len(txns),
            "flagged_count": len(high_risk) + len(med_risk),
            "high_risk_count": len(high_risk),
            "med_risk_count": len(med_risk),
            "low_risk_count": len(low_risk),
            "avg_risk": avg_risk,
            "prevented_loss": round(prevented_loss, 2),
            "blocked_count": len(blocked),
        },
        "channel_risk": channels,
        "transactions": txns[:250],
        "alerts": alerts[:100],
        "pattern_report": pat_rep,
        "groq_calls_total": GROQ_CALL_COUNT,
        "model_metrics": MODEL_BUNDLE.get("metrics", {}).get("test_metrics", {}),
    }


@app.post("/api/transactions/analyze")
def analyze_transaction(req: AnalyzeRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    global GROQ_CALL_COUNT
    if req.amount < 0:
        raise HTTPException(status_code=400, detail="Amount must be non-negative.")

    user = _current_user(authorization)
    txns, _, _ = _get_state_for_user(user)

    txn_id = f"FG-LIVE-{uuid.uuid4().hex[:6].upper()}"
    ts = req.timestamp.strip() or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    record = _score_and_wrap(
        txn_id=txn_id,
        timestamp=ts,
        amount=req.amount,
        currency=req.currency,
        transaction_type=req.transaction_type,
        payment_method=req.payment_method,
        counterparty=req.counterparty,
        counterparty_id=req.counterparty_id,
        description=req.description or f"Manual check: {req.counterparty or req.payment_method}",
        status="completed",
        reference_id=f"REF{random.randint(100000000, 999999999)}",
        source_file="manual_entry",
        is_new_device=req.is_new_device,
        is_new_payee=req.is_new_payee,
    )

    profile = build_user_pattern_profile(txns)
    groq_res, groq_err = groq_decide_manual_transaction(record, profile)
    groq_calls_used = 0
    if groq_res:
        GROQ_CALL_COUNT += 1
        groq_calls_used = 1
        record["risk_score"] = int(max(0, min(100, groq_res.get("risk_score", record["risk_score"]))))
        record["risk_tier"] = str(groq_res.get("risk_tier", record["risk_tier"])).upper()
        record["action_status"] = str(groq_res.get("action_status", record["action_status"])).upper()
        if isinstance(groq_res.get("reasons"), list) and groq_res["reasons"]:
            record["reasons"] = [str(r) for r in groq_res["reasons"]]
        if groq_res.get("pattern_note"):
            record["reasons"].append(f"Groq Pattern Note: {groq_res['pattern_note']}")
        record["decision_source"] = "groq_api"
    else:
        record["decision_source"] = f"local_fallback ({groq_err})"

    _persist_record_and_alert(record, user)
    return {"transaction": record, "groq_calls_used": groq_calls_used, "saved_to_account": bool(user)}


@app.post("/api/transactions/upload")
async def upload_transactions(
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    global GROQ_CALL_COUNT, GUEST_PATTERN_REPORT
    user = _current_user(authorization)
    txns, _, _ = _get_state_for_user(user)

    suffix = Path(file.filename or "upload.csv").suffix or ".csv"
    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        parsed = parse_files([tmp_path])
    finally:
        tmp_path.unlink(missing_ok=True)

    added: list[dict[str, Any]] = []
    for t in parsed.transactions[:500]:
        rec = _score_and_wrap(
            txn_id=f"FG-UP-{uuid.uuid4().hex[:6].upper()}",
            timestamp=t.timestamp,
            amount=float(t.amount or 0.0),
            currency=t.currency or "INR",
            transaction_type=t.transaction_type,
            payment_method=t.payment_method or "UPI",
            counterparty=t.counterparty or t.counterparty_id or t.description[:32] or "Unknown",
            counterparty_id=t.counterparty_id,
            description=t.description,
            status=t.status,
            reference_id=t.reference_id,
            source_file=file.filename or t.source_file,
        )
        added.append(rec)

    profile = build_user_pattern_profile(txns + added)
    groq_batch, groq_err = groq_decide_dataset_batch(added, profile)
    groq_calls_used = 0
    dataset_summary = None

    if groq_batch:
        GROQ_CALL_COUNT += 1
        groq_calls_used = 1
        decisions_by_id = {
            d.get("transaction_id"): d
            for d in (groq_batch.get("decisions") or [])
            if isinstance(d, dict) and d.get("transaction_id")
        }
        for rec in added:
            dec = decisions_by_id.get(rec["transaction_id"])
            if dec:
                rec["risk_score"] = int(max(0, min(100, dec.get("risk_score", rec["risk_score"]))))
                rec["risk_tier"] = str(dec.get("risk_tier", rec["risk_tier"])).upper()
                rec["action_status"] = str(dec.get("action_status", rec["action_status"])).upper()
                if dec.get("reason"):
                    groq_reason = f"Groq AI: {dec['reason']}"
                    existing_reasons = [r for r in rec.get("reasons", []) if "Normal transaction pattern" not in r]
                    rec["reasons"] = [groq_reason] + [r for r in existing_reasons if r != groq_reason]
            rec["decision_source"] = "groq_api"

        dataset_summary = {
            "summary": groq_batch.get("summary", ""),
            "detected_patterns": groq_batch.get("detected_patterns", []),
            "decision_source": "groq_api",
        }
        pat_obj = {
            "overall_risk_posture": "ELEVATED" if decisions_by_id else "LOW",
            "executive_summary": groq_batch.get("summary", ""),
            "patterns_found": [
                {"title": p, "severity": "HIGH", "affected_txn_ids": [], "explanation": p}
                for p in (groq_batch.get("detected_patterns") or [])
            ],
            "decision_source": "groq_api",
        }
        if user:
            save_user_pattern_report(user["id"], pat_obj)
        else:
            GUEST_PATTERN_REPORT = pat_obj

    for rec in reversed(added):
        _persist_record_and_alert(rec, user)

    return {
        "filename": file.filename,
        "imported_count": len(added),
        "groq_calls_used": groq_calls_used,
        "groq_error": groq_err,
        "saved_to_account": bool(user),
        "dataset_decisions_summary": dataset_summary,
        "parsing_report": {
            "total_records_detected": parsed.report.total_records_detected,
            "successfully_parsed": parsed.report.successfully_parsed,
            "records_requiring_review": parsed.report.records_requiring_review,
            "records_rejected": parsed.report.records_rejected,
            "failure_reasons": parsed.report.failure_reasons,
        },
        "transactions": added[:50],
    }


@app.post("/api/patterns/analyze")
def analyze_all_user_patterns(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    global GROQ_CALL_COUNT, GUEST_PATTERN_REPORT
    user = _current_user(authorization)
    txns, _, _ = _get_state_for_user(user)

    profile = build_user_pattern_profile(txns)
    groq_report, groq_err = groq_analyze_all_patterns(txns, profile)
    groq_calls_used = 0

    if groq_report:
        GROQ_CALL_COUNT += 1
        groq_calls_used = 1
        by_id = {t["transaction_id"]: t for t in txns}
        for item in groq_report.get("anomalous_transactions") or []:
            if not isinstance(item, dict):
                continue
            tid = item.get("transaction_id")
            if tid in by_id:
                rec = by_id[tid]
                rec["risk_score"] = int(max(0, min(100, item.get("final_risk_score", rec["risk_score"]))))
                rec["risk_tier"] = str(item.get("final_tier", rec["risk_tier"])).upper()
                rec["action_status"] = str(item.get("final_action", rec["action_status"])).upper()
                if item.get("reason"):
                    groq_reason = f"Groq Pattern Audit: {item['reason']}"
                    existing_reasons = [r for r in rec.get("reasons", []) if "Normal transaction pattern" not in r]
                    rec["reasons"] = [groq_reason] + [r for r in existing_reasons if r != groq_reason]
                rec["decision_source"] = "groq_api"
                _persist_record_and_alert(rec, user)

        pat_obj = {**groq_report, "decision_source": "groq_api", "profile": profile}
        if user:
            save_user_pattern_report(user["id"], pat_obj)
        else:
            GUEST_PATTERN_REPORT = pat_obj
        return {"report": pat_obj, "groq_calls_used": groq_calls_used}

    fallback_obj = {
        "overall_risk_posture": "ELEVATED" if profile.get("exact_amount_repeat_patterns") or profile.get("high_amount_spikes") else "LOW",
        "executive_summary": f"Local pattern fallback ({groq_err}): {len(profile.get('high_amount_spikes', []))} amount spikes and {len(profile.get('exact_amount_repeat_patterns', []))} repeat-amount pairs detected.",
        "patterns_found": [],
        "decision_source": "local_fallback",
        "profile": profile,
    }
    if user:
        save_user_pattern_report(user["id"], fallback_obj)
    else:
        GUEST_PATTERN_REPORT = fallback_obj
    return {"report": fallback_obj, "groq_calls_used": 0}


@app.post("/api/merchants/verify")
def verify_merchant(req: MerchantVerifyRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Verify a merchant or UPI VPA using deterministic checks, user history, and 1 Groq API call."""
    global GROQ_CALL_COUNT
    name = req.merchant_name.strip()
    cid = req.counterparty_id.strip()
    ctx = req.context.strip()
    if not name and not cid:
        raise HTTPException(status_code=400, detail="Provide at least a Merchant Name or UPI ID / Account ID.")

    user = _current_user(authorization)
    txns, _, _ = _get_state_for_user(user)

    # Cross-check user's transaction history
    matched_txns = [
        t
        for t in txns
        if (name and name.lower() in str(t.get("counterparty", "")).lower())
        or (cid and cid.lower() == str(t.get("counterparty_id", "")).lower())
    ]
    flagged_matches = [t for t in matched_txns if t.get("risk_score", 0) >= 30]
    blocked_matches = [t for t in matched_txns if t.get("action_status") == "BLOCKED"]

    # Deterministic UPI VPA & keyword checks
    known_psp_handles = {
        "okicici", "okaxis", "oksbi", "okhdfcbank", "ybl", "ibl", "axl",
        "icici", "hdfcbank", "axisbank", "yesbank", "paytm", "sbi",
    }
    is_vpa = "@" in cid and " " not in cid
    handle = cid.split("@", 1)[1].lower() if is_vpa else ""
    recognized_psp = handle in known_psp_handles if is_vpa else False

    combined = f"{name} {cid} {ctx}".lower()
    scam_terms = [
        kw for kw in ("kyc", "refund", "lottery", "prize", "urgent", "verify", "reward", "helpline", "support-desk", "escrow", "offshore", "mule")
        if kw in combined
    ]

    local_signals = {
        "is_valid_upi_vpa_format": is_vpa,
        "upi_psp_handle": handle or None,
        "recognized_psp_handle": recognized_psp,
        "is_customer_prefix_id": cid.upper().startswith("C") and cid[1:].isdigit(),
        "is_merchant_prefix_id": cid.upper().startswith("M") and cid[1:].isdigit(),
        "scam_keywords_detected": scam_terms,
        "history_matches": len(matched_txns),
        "history_flagged_count": len(flagged_matches),
        "history_blocked_count": len(blocked_matches),
    }

    query_obj = {
        "merchant_name": name,
        "counterparty_id": cid,
        "amount": req.amount,
        "context": ctx,
    }
    groq_res, groq_err = groq_verify_merchant(query_obj, local_signals)
    if groq_res:
        GROQ_CALL_COUNT += 1
        return {
            "trust_score": int(max(0, min(100, groq_res.get("trust_score", 50)))),
            "verdict": str(groq_res.get("verdict", "CAUTION")).upper(),
            "summary": groq_res.get("summary", ""),
            "red_flags": groq_res.get("red_flags", []),
            "green_flags": groq_res.get("green_flags", []),
            "recommendation": groq_res.get("recommendation", ""),
            "local_signals": local_signals,
            "decision_source": "groq_api",
            "groq_calls_used": 1,
        }

    # Deterministic fallback if Groq is unavailable
    score = 75 if recognized_psp else 55
    red_flags: list[str] = []
    green_flags: list[str] = []
    if recognized_psp:
        green_flags.append(f"Recognized UPI PSP handle (@{handle})")
    if matched_txns and not flagged_matches:
        score += 15
        green_flags.append(f"{len(matched_txns)} clean prior transaction(s) in your history")
    if scam_terms:
        score -= 45
        red_flags.append(f"Suspicious impersonation keywords: {', '.join(scam_terms)}")
    if blocked_matches:
        score -= 35
        red_flags.append(f"{len(blocked_matches)} previously blocked transaction(s) with this counterparty")
    score = max(0, min(100, score))
    verdict = "VERIFIED" if score >= 75 and not red_flags else ("HIGH_RISK" if score < 40 else "CAUTION")
    return {
        "trust_score": score,
        "verdict": verdict,
        "summary": f"Local verification fallback ({groq_err}).",
        "red_flags": red_flags,
        "green_flags": green_flags,
        "recommendation": "Avoid approving collect requests or sharing your UPI PIN." if verdict != "VERIFIED" else "Merchant appears consistent with standard handles.",
        "local_signals": local_signals,
        "decision_source": "local_fallback",
        "groq_calls_used": 0,
    }


@app.post("/api/transactions/simulate")
def simulate_transactions(count: int = 1, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    user = _current_user(authorization)
    presets = [
        ("Blue Tokai Coffee", "bluetokai@icici", 320.0, "UPI", "debit", False, False, "Morning coffee"),
        ("KYC Urgent Verify", "kyc-update@okaxis", 49500.0, "UPI", "debit", True, True, "Urgent KYC refund verify"),
        ("Swiggy Instamart", "swiggy@axisbank", 640.0, "UPI", "debit", False, False, "Groceries order"),
        ("Unknown Account C992817", "C992817441", 245000.0, "bank transfer", "debit", True, True, "Late-night transfer"),
        ("Zomato Order", "zomato@hdfcbank", 490.0, "UPI", "debit", False, False, "Dinner delivery"),
        ("Lottery Prize Claim", "prize-claim@ybl", 18000.0, "UPI", "debit", True, True, "Lottery reward verification"),
    ]
    created = []
    for _ in range(max(1, min(count, 10))):
        name, cid, amt, method, ttype, new_dev, new_payee, desc = random.choice(presets)
        ts = (
            datetime.now().replace(hour=2, minute=14).strftime("%Y-%m-%d %H:%M:%S")
            if new_dev and amt >= 40000
            else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        rec = _score_and_wrap(
            txn_id=f"FG-SIM-{uuid.uuid4().hex[:6].upper()}",
            timestamp=ts,
            amount=amt,
            currency="INR",
            transaction_type=ttype,
            payment_method=method,
            counterparty=name,
            counterparty_id=cid,
            description=desc,
            status="completed",
            reference_id=f"SIM{random.randint(100000000, 999999999)}",
            source_file="live_simulator",
            is_new_device=new_dev,
            is_new_payee=new_payee,
        )
        _persist_record_and_alert(rec, user)
        created.append(rec)
    return {"created": created}


@app.patch("/api/alerts/{txn_id}")
def resolve_alert(
    txn_id: str,
    req: AlertActionRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    res_upper = req.resolution.upper()
    if res_upper not in {"SAFE", "BLOCKED"}:
        raise HTTPException(status_code=400, detail="resolution must be SAFE or BLOCKED")

    user = _current_user(authorization)
    if user:
        updated = update_user_alert_resolution(user["id"], txn_id, res_upper)
        if not updated:
            raise HTTPException(status_code=404, detail="Transaction not found")
        return {"transaction": updated}

    updated_txn = None
    for t in GUEST_TRANSACTIONS:
        if t["transaction_id"] == txn_id:
            t["action_status"] = "APPROVED" if res_upper == "SAFE" else "BLOCKED"
            updated_txn = t
            break

    for a in GUEST_ALERTS:
        if a["transaction_id"] == txn_id:
            a["resolution"] = res_upper

    if updated_txn is None:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return {"transaction": updated_txn}


@app.post("/api/chat")
def ai_safety_chat(req: ChatRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    global GROQ_CALL_COUNT
    user = _current_user(authorization)
    txns, _, pat_rep = _get_state_for_user(user)

    q = req.message.strip()
    profile = build_user_pattern_profile(txns)
    reply, err = groq_chat_reply(q, txns, profile, pat_rep)
    if reply:
        GROQ_CALL_COUNT += 1
        return {"reply": reply, "groq_calls_used": 1, "decision_source": "groq_api"}

    flagged = [t for t in txns if t["risk_score"] >= 30]
    top_flagged = flagged[0] if flagged else None
    if top_flagged:
        return {
            "reply": f"(Fallback: {err}) Top flagged transaction is {top_flagged['transaction_id']} ({top_flagged['counterparty']}, ₹{top_flagged['amount']:,.2f}, Risk {top_flagged['risk_score']}/100).",
            "groq_calls_used": 0,
            "decision_source": "local_fallback",
        }
    return {"reply": f"Monitoring {len(txns)} transactions. Ask about flagged transactions or UPI safety.", "groq_calls_used": 0}
