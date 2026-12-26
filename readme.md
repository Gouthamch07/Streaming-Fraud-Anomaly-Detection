# Real-Time Fraud & Anomaly Detection Engine

An end-to-end streaming data engineering and machine learning pipeline that scores live credit card transactions in **~4–8 ms** using **Redpanda (Kafka API)**, **Redis Sorted Sets**, **DuckDB**, and **ONNX Runtime** (LightGBM + Isolation Forest).

Built on the **IEEE-CIS Fraud Detection** dataset (~1.1M total transactions across train/test), this project bridges **Data Engineering** (lakehouse ingestion, point-in-time feature parity, partitioned event streaming, dead-letter queues) and **ML Engineering** (chronological validation, hybrid supervised/unsupervised scoring, sub-5ms ONNX inference).

---

## Architecture

```text
[Raw CSVs (1.3 GB)]
       │
       ▼  (DuckDB Out-of-Core Medallion ETL)
[Bronze / Silver / Gold Parquet Lakehouse]
       │  • Surrogate entity keys (uid3 = card + addr + origin_day)
       │  • Strict Point-in-Time (PIT) SQL windows (1h / 6h / 24h / 30d)
       │  • 15-component PCA fit strictly on train V1..V339
       │
       ├──────────────────────────► [Offline Training & ONNX Export]
       │                             • 4-Fold TimeSeriesSplit CV (gap=3,000 rows)
       │                             • LightGBM + Isolation Forest -> .onnx
       │
       ▼  (Chronological Stream Replay)
[Redpanda Topic: raw_transactions] (Partitioned by uid3)
       │
       ▼
[Stream Consumer] ──(malformed/errors)──► [Redpanda DLQ: raw_transactions_dlq]
       │
       ▼
[FastAPI Scoring Service]
       ├──► [Redis ZSET Feature Store] ──► Rolling 1h/6h/24h velocity (~0.8–1.5 ms)
       ├──► [ONNX Runtime Engine]      ──► Hybrid LightGBM + IsoForest (~2.5–5.0 ms)
       └──► [Prometheus /metrics]
       │
       ▼
[Redpanda Topic: fraud_decisions] ──► APPROVE | STEP_UP_2FA | BLOCK
```

---

## Benchmarks & Business Impact (Out-of-Time Holdout)

To prevent future data leakage, models were validated using **4-fold expanding-window `TimeSeriesSplit`** (with a 3,000-row embargo gap) and evaluated on an untouched **20% future chronological holdout** (118,108 transactions, ~3.4% fraud rate).

### Model & Latency Metrics

| Metric | Result | Notes |
|---|---|---|
| **4-Fold Temporal CV ROC-AUC** | `0.8823 ± 0.0195` | Expanding window across chronological folds |
| **4-Fold Temporal CV PR-AUC** | `0.4662 ± 0.0465` | ~13x lift over `0.035` random baseline |
| **Out-of-Time Holdout ROC-AUC** | `0.8947` | Untouched final 20% future transactions |
| **Out-of-Time Holdout PR-AUC** | `0.4578` | Evaluated via compiled ONNX graphs |
| **ONNX Numerical Parity** | `8.23e-08` max drift | Verified against native LightGBM predictions |
| **End-to-End Inference Latency** | `3.6 ms – 8.6 ms` | Redis lookup (`~1.0 ms`) + Dual ONNX (`~2.8 ms`) |

### Decision Engine Impact (118,108 Future Transactions / \$609.9K Fraud Volume)

| Decision Tier | Score Threshold | Fraud Attacks Stopped | Fraud Dollars Saved | Legitimate Shoppers |
|---|---|---|---|---|
| **`BLOCK`** | `>= 0.80` | 1,265 (31.1%) | — | 1,566 (1.4% false decline) |
| **`STEP_UP_2FA`** | `0.45 – 0.79` | 1,283 (31.6%) | — | 9,039 (7.9% 2FA challenge) |
| **`APPROVE`** | `< 0.45` | 1,516 (missed) | — | 103,439 (90.7% instant approval) |
| **Total Caught** | **`>= 0.45`** | **2,548 / 4,064 (62.7%)** | **\$373,128.64 (61.2%)** | — |

---

## Engineering Challenges & How I Solved Them

1. **Out-of-Memory Crashes on 1.3 GB Raw CSVs (8 GB RAM Limit):**
   * *Problem:* Loading `train_transaction.csv` (683 MB) and `train_identity.csv` directly into Pandas spiked unified memory past 4 GB and caused heavy disk swapping.
   * *Solution:* Replaced Pandas ETL with **DuckDB** (`memory_limit='2GB'`) to convert raw CSVs into Snappy-compressed Parquet files out-of-core, and cast the 339 `V`-columns to `float32` prior to PCA.
2. **Preventing Point-in-Time Leakage & Online/Offline Skew:**
   * *Problem:* Standard SQL window frames (`CURRENT ROW`) leak the active transaction into its own historical baseline, while random K-Fold leaks same-day fraud bursts across train and validation.
   * *Solution:* Enforced `RANGE BETWEEN INTERVAL '1' HOUR PRECEDING AND INTERVAL '1' SECOND PRECEDING` in DuckDB to match Redis's exclusive `ZRANGEBYSCORE key (ts - 3600) (ts` lookup, and verified 100% parity with an automated `pytest` suite (`tests/test_feature_parity.py`).
3. **Non-Compliant `NaN` Serialization & Poison-Pill Events in Kafka:**
   * *Problem:* Pandas DataFrames exported `NaN` floats into JSON payloads, causing strict RFC-compliant HTTP clients (`requests`) to fail mid-stream and risk blocking partition consumption.
   * *Solution:* Sanitized `NaN`/`Inf` values to JSON `null` at the producer/consumer boundary, disabled auto-commits (`enable.auto.commit=False`), and added a **Dead-Letter Queue (`raw_transactions_dlq`)** so malformed records are isolated without halting healthy partitions.
4. **Heavy JVM Overhead in Local Streaming:**
   * *Problem:* Running traditional Zookeeper + Apache Kafka + Spark exceeded local container memory budgets.
   * *Solution:* Used **Redpanda** (C++ Kafka-compatible broker capped at 512 MB RAM) alongside **Redis** (128 MB LRU cache), keeping the entire Docker stack under ~750 MB RAM.

---

## Project Structure

```text
├── src/
│   ├── ingestion/
│   │   └── build_lakehouse.py          # Raw CSV -> Bronze & Silver Parquet (DuckDB)
│   ├── features/
│   │   └── build_features.py           # PIT SQL windows, uid3 construction, V-col PCA
│   ├── training/
│   │   ├── train_models.py             # 4-fold TimeSeriesSplit, LightGBM + IsoForest -> ONNX
│   │   └── evaluate_business_impact.py # Out-of-time confusion matrix & dollar-saved report
│   ├── streaming/
│   │   ├── producer.py                 # Chronological replay partitioned by uid3
│   │   └── consumer.py                 # Manual-commit consumer with DLQ routing
│   └── serving/
│       └── app.py                      # FastAPI + Redis ZSET feature store + Dual ONNX + Prometheus
├── tests/
│   └── test_feature_parity.py          # Automated DuckDB vs. Redis online/offline parity test
├── artifacts/
│   └── model_manifest.json             # Tracked feature schema, CV metrics, and thresholds
├── docker-compose.yml                  # Redpanda, Redpanda Console, and Redis
└── requirements.txt
```

---

## Quickstart

### 1. Environment & Infrastructure
```bash
# Install OpenMP (required for LightGBM on macOS) and Python dependencies
brew install libomp
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Start Redpanda, Redpanda Console (http://localhost:8080), and Redis
docker compose up -d
```

### 2. Build Lakehouse, Engineer Features & Train ONNX Models
Place the four IEEE-CIS CSV files (`train_transaction.csv`, `train_identity.csv`, `test_transaction.csv`, `test_identity.csv`) inside `data/raw/`, then run:
```bash
python3 src/ingestion/build_lakehouse.py
python3 src/features/build_features.py
python3 src/training/train_models.py
python3 src/training/evaluate_business_impact.py
```

### 3. Verify Online/Offline Feature Parity
```bash
python3 -m pytest -v
```

### 4. Run Real-Time Streaming Inference
Open three terminal tabs with `.venv` activated:
```bash
# Terminal 1: Start FastAPI + Redis + ONNX Scoring Service (metrics at /metrics)
uvicorn src.serving.app:app --port 8000

# Terminal 2: Start Redpanda Stream Consumer
python3 src/streaming/consumer.py

# Terminal 3: Replay Unseen Test Transactions
python3 src/streaming/producer.py
```
