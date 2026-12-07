"""SQLite-backed user authentication and per-user transaction/alert history."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "finguard.db"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create auth and user history tables if they do not exist."""
    with _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                transaction_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(user_id, transaction_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                alert_id TEXT NOT NULL,
                transaction_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(user_id, transaction_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_pattern_reports (
                user_id INTEGER PRIMARY KEY,
                report_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )


def _hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return dk.hex()


def create_user(name: str, email: str, password: str) -> tuple[dict[str, Any] | None, str | None]:
    """Register a new user and return (session_payload, error_message)."""
    clean_email = email.strip().lower()
    clean_name = name.strip()
    if not clean_name or not clean_email or len(password) < 4:
        return None, "Name, valid email, and password (min 4 chars) are required."

    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    now = datetime.now(timezone.utc).isoformat()

    try:
        with _conn() as conn:
            cur = conn.execute(
                "INSERT INTO users (name, email, password_hash, salt, created_at) VALUES (?, ?, ?, ?, ?)",
                (clean_name, clean_email, pw_hash, salt, now),
            )
            user_id = cur.lastrowid
            token = secrets.token_urlsafe(32)
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_id, now),
            )
            return {"token": token, "user": {"id": user_id, "name": clean_name, "email": clean_email}}, None
    except sqlite3.IntegrityError:
        return None, "An account with this email already exists."


def authenticate_user(email: str, password: str) -> tuple[dict[str, Any] | None, str | None]:
    """Verify credentials and issue a new session token."""
    clean_email = email.strip().lower()
    with _conn() as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash, salt FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
        if not row:
            return None, "Invalid email or password."

        candidate_hash = _hash_password(password, row["salt"])
        if not secrets.compare_digest(candidate_hash, row["password_hash"]):
            return None, "Invalid email or password."

        token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, row["id"], now),
        )
        return {
            "token": token,
            "user": {"id": row["id"], "name": row["name"], "email": row["email"]},
        }, None


def get_user_by_token(token: str | None) -> dict[str, Any] | None:
    if not token:
        return None
    with _conn() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.name, u.email
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        return dict(row) if row else None


def revoke_token(token: str | None) -> None:
    if not token:
        return
    with _conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))


def save_user_transaction(user_id: int, record: dict[str, Any]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO user_transactions (user_id, transaction_id, payload_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, transaction_id) DO UPDATE SET payload_json = excluded.payload_json
            """,
            (user_id, record["transaction_id"], json.dumps(record), now),
        )


def save_user_alert(user_id: int, alert: dict[str, Any]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO user_alerts (user_id, alert_id, transaction_id, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, transaction_id) DO UPDATE SET payload_json = excluded.payload_json
            """,
            (user_id, alert["alert_id"], alert["transaction_id"], json.dumps(alert), now),
        )


def load_user_history(user_id: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    with _conn() as conn:
        tx_rows = conn.execute(
            "SELECT payload_json FROM user_transactions WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        al_rows = conn.execute(
            "SELECT payload_json FROM user_alerts WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        pat_row = conn.execute(
            "SELECT report_json FROM user_pattern_reports WHERE user_id = ?",
            (user_id,),
        ).fetchone()

    txns = [json.loads(r["payload_json"]) for r in tx_rows]
    alerts = [json.loads(r["payload_json"]) for r in al_rows]
    pat = json.loads(pat_row["report_json"]) if pat_row else None
    return txns, alerts, pat


def save_user_pattern_report(user_id: int, report: dict[str, Any]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO user_pattern_reports (user_id, report_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET report_json = excluded.report_json, updated_at = excluded.updated_at
            """,
            (user_id, json.dumps(report), now),
        )


def update_user_alert_resolution(user_id: int, txn_id: str, resolution: str) -> dict[str, Any] | None:
    with _conn() as conn:
        tx_row = conn.execute(
            "SELECT payload_json FROM user_transactions WHERE user_id = ? AND transaction_id = ?",
            (user_id, txn_id),
        ).fetchone()
        if not tx_row:
            return None

        txn = json.loads(tx_row["payload_json"])
        txn["action_status"] = "APPROVED" if resolution == "SAFE" else "BLOCKED"
        conn.execute(
            "UPDATE user_transactions SET payload_json = ? WHERE user_id = ? AND transaction_id = ?",
            (json.dumps(txn), user_id, txn_id),
        )

        al_row = conn.execute(
            "SELECT payload_json FROM user_alerts WHERE user_id = ? AND transaction_id = ?",
            (user_id, txn_id),
        ).fetchone()
        if al_row:
            al = json.loads(al_row["payload_json"])
            al["resolution"] = resolution
            conn.execute(
                "UPDATE user_alerts SET payload_json = ? WHERE user_id = ? AND transaction_id = ?",
                (json.dumps(al), user_id, txn_id),
            )

        return txn
