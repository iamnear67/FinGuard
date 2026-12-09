# FinGuard – Intelligent Financial Fraud Detection

> **Hackathon Showcase Project (WIZ 12)**  
> Built in a **1.5-hour hackathon** by **Prakhar Trikha** and **Sreyanshi Singh** (Github ID - https://github.com/pwoohoo).  
> This repository is a **public, source-available showcase** for demonstration and non-commercial educational viewing only (see [LICENSE](./LICENSE)).

---

## Overview
**FinGuard** is an AI-powered financial fraud detection platform that ingests messy transaction statements (CSV, Excel, Google Pay PDFs), standardises them into a unified 12-column schema, scores every transaction from `0` to `100` for fraud risk, and detects cross-transaction scam patterns.

## Techniques, EDA & Models Used
1. **Exploratory Data Analysis (EDA) (`result.txt`):**
   - Analyzed **6,362,620** transactions (`8,213` fraud cases, **0.1291%** class imbalance).
   - Identified **100%** fraud concentration in `TRANSFER` (`0.7688%`) and `CASH_OUT` (`0.1840%`) channels, and **100%** targeting `C...` customer accounts (`0` targeting `M...` merchants).
   - Discovered a **~5.91x** higher median amount for fraud (`441,423.44` vs. `74,684.72`) and **98.05%** complete account-drain behavior (`newbalanceOrig == 0`).
2. **Data Standardisation & Ingestion (`finguard_parser/`):**
   - Multi-format parser supporting `.csv`, `.xlsx`/`.xls`, `.pdf` (including multi-page Google Pay statements), and `.txt` with conservative alias mapping and strict validation reporting.
3. **Feature Engineering (`finguard_ml.py`):**
   - Extracts **14 numeric & behavioral features** (`amount`, `log_amount`, `is_round_amount`, `is_high_amount`, direction flags, channel flags, and counterparty prefix flags).
4. **Machine Learning Classifier (`train_model.py`):**
   - **Model:** `HistGradientBoostingClassifier` (`class_weight="balanced"`, `max_iter=120`, `learning_rate=0.08`).
   - **Validation:** Stratified **90% train** (`5,726,358` rows) / **10% held-out test** (`636,262` rows, `821` frauds) → **0.9143 ROC-AUC**, **0.1869 PR-AUC**, **78.93% Recall**.
5. **Hybrid Behavioral Guardrails & 1-Call Groq LLM (`groq_engine.py`):**
   - Combines ML probabilities with late-night (`00:00–05:00`) & social-engineering keyword checks, plus **1 single Groq API call** (`openai/gpt-oss-20b`) per upload, manual check, pattern audit, merchant verification, or chat query.

## Key Features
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
Open **http://127.0.0.1:8000** in your browser and drag-and-drop **`testing_data_final.csv`** into **Transaction Monitor → Batch Statement Upload**.

## License
Licensed under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](./LICENSE)).  
Source-available for non-commercial, educational, and showcase purposes only. **Commercial use is strictly prohibited** without written permission from **Prakhar Trikha** and **Sreyanshi Singh**.
