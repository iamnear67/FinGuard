# FinGuard – Intelligent Financial Fraud Detection

> **Hackathon Showcase Project (WIZ 12)**  
> Built in a **1.5-hour hackathon** by **Prakhar Trikha** and **Sreyanshi Singh**.  
> This repository is a **public, source-available showcase** for demonstration and non-commercial educational viewing only (see [LICENSE](./LICENSE)).

---

## Overview
**FinGuard** is an AI-powered financial fraud detection platform that ingests messy transaction statements (CSV, Excel, Google Pay PDFs), standardises them into a unified 12-column schema, scores every transaction from `0` to `100` for fraud risk, and detects cross-transaction scam patterns.

## Key Features
- **Universal Transaction Parser (`finguard_parser/`):** Reads `.csv`, `.xlsx`/`.xls`, `.pdf` (including multi-page Google Pay statements), and `.txt` into a single 12-column schema without fabricating missing fields.
- **ML Fraud Engine (`finguard_ml.py`, `train_model.py`):** `HistGradientBoostingClassifier` trained on a 90/10 stratified split of 6,362,620 PaySim-format transactions (`5,726,358` train / `636,262` held-out test; **0.9143 ROC-AUC**, **78.93% Recall**).
- **1-Call Groq AI Pattern & Decision Engine (`groq_engine.py`):** Computes user-wide statistics and uses **1 Groq API call** per upload, manual check, pattern audit, merchant verification, or chat query.
- **Interactive Dashboard & Smart Alerts (`app.py`, `frontend.html`):**
  - **Dashboard & Analytics:** Live KPIs, Chart.js telemetry, cross-transaction pattern audit, and clickable ledger rows with full multi-section risk justifications.
  - **Transaction Monitor:** Single-transaction analyzer + drag-and-drop batch statement uploader.
  - **Smart Alerts Center:** Filterable alerts with one-click `Mark Safe` / `Confirm Fraud`.
  - **Verify Merchant:** Checks UPI handles (`name@psp`), impersonation keywords, and transaction history.
  - **AI Safety Assistant:** Interactive chatbot grounded in live session data.
  - **Account Persistence (`auth_db.py`) & UI Modes:** Native SQLite login/signup for saved history, guest mode resets to `0` on refresh, Dark/Light mode, and mobile-responsive layout.

## Quick Start (Local Demo)
```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Add your Groq API key in `Groq API.txt` or set `GROQ_API_KEY`
# Without a key, FinGuard automatically falls back to the local ML + behavioral rule engine.

# 3. Start the FastAPI server
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser and drag-and-drop `synthetic_20_anomalies.csv` into **Transaction Monitor → Batch Statement Upload**.

## License
Licensed under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](./LICENSE)).  
Source-available for non-commercial, educational, and showcase purposes only. **Commercial use is strictly prohibited** without written permission from **Prakhar Trikha** and **Sreyanshi Singh**.
