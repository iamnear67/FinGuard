# FinGuard – Project Progress

Last updated: 2026-12-03 11:10 IST

## Completed
- [x] **Transaction Parser & Standardisation** (`finguard_parser/`, `parse_transactions.py`)
  - Supports CSV, Excel (`.xlsx`), and PDF (including Google Pay statements).
  - Verified on `default.csv` (20 rows), `bank_transactions_data_2.csv` (2,512 rows), and `gpay-statement-20250701-20250930_compress.pdf` (146 rows).
- [x] **Training Dataset Conversion** (`convert_training_data.py`)
  - Stream-converted `DATA.CSV.csv` (6,362,620 rows) into `output/standardized_DATA.CSV.csv` with `is_fraud` (8,213 positives) and `is_flagged_fraud` (16 positives).
- [x] **Fraud Detection Model Trained (90/10 Stratified Split)** (`train_model.py`, `finguard_ml.py`)
  - Train set (90%): **5,726,358** rows (`7,392` fraud positives)
  - Held-out Test set (10%): **636,262** rows (`821` fraud positives)
  - Model: `HistGradientBoostingClassifier(class_weight="balanced")`
  - Held-out Test Metrics: ROC-AUC **0.9143**, PR-AUC **0.1869**, Recall@0.5 **0.7893** (648/821 caught), Precision@0.5 **0.0067**.
  - Saved to `models/finguard_fraud_model.joblib` & `models/training_metrics.json`.
- [x] **Backend API & Functional Frontend** (`app.py`, `frontend.html`)
  - Completed all 4 views in `frontend.html` (Dashboard & Analytics, Transaction Monitor + File Upload, Smart Alerts Center, AI Safety Assistant).
  - Wired to FastAPI backend (`app.py`) using `finguard_parser` and the trained ML model.
- [x] **Deployed on Localhost**
  - Live at `http://127.0.0.1:8000` (`uvicorn app:app --host 127.0.0.1 --port 8000`).

## Completed
- [x] **EDA Summary Added (`result.txt`)**
  - Documented verified findings from `DATA.CSV.csv` (0.1291% fraud rate, 100% in `TRANSFER`/`CASH_OUT` & `C...` destinations, 5.91x higher median amount, 98.05% account-drain pattern).
