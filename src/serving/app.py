import json
from pathlib import Path
import time
import joblib
import numpy as np
import onnxruntime as ort
from prometheus_client import Counter, Histogram, generate_latest
import redis
from starlette.responses import Response
from fastapi import FastAPI
from pydantic import BaseModel

ARTIFACTS_DIR = Path("artifacts")

# 1. Load Model Manifest, Vocabularies, and Compiled ONNX Graphs
with open(ARTIFACTS_DIR / "model_manifest.json") as f:
  MANIFEST = json.load(f)

FEATURE_COLS = MANIFEST["feature_cols"]
CATEGORICAL_COLS = set(MANIFEST["categorical_cols"])
ANOMALY_COLS = MANIFEST["anomaly_feature_cols"]
THRESHOLDS = MANIFEST["thresholds"]
CAT_VOCAB = joblib.load(ARTIFACTS_DIR / "cat_vocab.joblib")

LGB_SESSION = ort.InferenceSession(str(ARTIFACTS_DIR / "lgbm_fraud.onnx"))
ISO_SESSION = ort.InferenceSession(
    str(ARTIFACTS_DIR / "isoforest_anomaly.onnx")
)

app = FastAPI(title="Real-Time Fraud & Anomaly Scoring Engine")
r = redis.Redis(host="localhost", port=6379, decode_responses=True)

# 2. Prometheus Observability Metrics
TX_COUNTER = Counter(
    "fraud_transactions_total",
    "Total scored transactions by decision",
    ["decision"],
)
LATENCY_HIST = Histogram(
    "fraud_scoring_latency_ms",
    "End-to-end scoring latency in milliseconds",
    buckets=[1, 2, 5, 10, 15, 25, 50, 100],
)
SCORE_HIST = Histogram(
    "fraud_risk_score_distribution",
    "Distribution of hybrid fraud risk scores",
    buckets=[0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 0.9, 1.0],
)

class LiveTransaction(BaseModel):
  transaction_id: int
  uid3: str
  event_ts: float
  features: dict  # Stateless + precomputed PCA features from stream event

def compute_online_redis_features(
    tx: LiveTransaction,
) -> tuple[dict, float, float]:
  """
    Computes live rolling velocity in Redis ZSET (<2ms) and fetches 30d profile baseline.
    Returns (updated_features_dict, redis_latency_ms, onnx_latency_ms)
    """
  t_redis = time.perf_counter()
  vel_key = f"vel:{tx.uid3}"
  prof_key = f"prof:{tx.uid3}"

  ts = tx.event_ts
  amt = float(tx.features["transaction_amt"])
  prod_cd = str(tx.features.get("product_cd", "MISSING"))

  pipe = r.pipeline()
  # Evict events older than 24h to keep Redis RAM tiny
  pipe.zremrangebyscore(vel_key, "-inf", ts - 86400)
  # Fetch past 24h events strictly BEFORE current timestamp (matches SQL 1 SECOND PRECEDING)
  pipe.zrangebyscore(vel_key, ts - 86400, f"({ts}", withscores=True)
  # Idempotent insert of current event (replays won't double count!)
  pipe.zadd(vel_key, {f"{tx.transaction_id}:{amt}:{prod_cd}": ts})
  pipe.expire(vel_key, 86400)
  # Fetch 30d historical profile hash if available
  pipe.hgetall(prof_key)
  _, past_24h, _, _, profile = pipe.execute()

  count_1h = count_6h = count_24h = 0
  sum_1h = sum_24h = 0.0
  last_ts = None

  for member, score_ts in past_24h:
    _, prev_amt_str, _ = member.split(":", 2)
    prev_amt = float(prev_amt_str)
    age = ts - score_ts

    count_24h += 1
    sum_24h += prev_amt
    if age <= 21600:
      count_6h += 1
    if age <= 3600:
      count_1h += 1
      sum_1h += prev_amt
    if last_ts is None or score_ts > last_ts:
      last_ts = score_ts

  secs_since_last = (ts - last_ts) if last_ts is not None else -1.0

  # Blend live Redis velocity with 30d profile baseline
  avg_30d = float(profile.get("avg_amt_30d", 0.0)) if profile else 0.0
  std_30d = float(profile.get("std_amt_30d", 0.0)) if profile else 0.0

  enriched = dict(tx.features)
  enriched["secs_since_last_tx_uid3"] = secs_since_last
  enriched["uid3_tx_count_1h"] = count_1h
  enriched["uid3_tx_count_6h"] = count_6h
  enriched["uid3_tx_count_24h"] = count_24h
  enriched["uid3_amt_sum_1h"] = sum_1h
  enriched["uid3_amt_sum_24h"] = sum_24h

  if avg_30d > 0:
    enriched["amt_to_30d_mean_ratio"] = amt / avg_30d
    enriched["amt_diff_30d_mean"] = amt - avg_30d
    enriched["amt_zscore_30d"] = (
        (amt - avg_30d) / std_30d if std_30d > 0 else 0.0
    )

  redis_ms = (time.perf_counter() - t_redis) * 1000
  return enriched, redis_ms

@app.get("/metrics")
def metrics():
  return Response(generate_latest(), media_type="text/plain")

@app.post("/score")
def score_transaction(tx: LiveTransaction):
  t0 = time.perf_counter()

  # 1. Online Feature Store Lookup & Update
  enriched, redis_ms = compute_online_redis_features(tx)

  # 2. Vectorize Feature Row in Exact Training Column Order
  row_vec = np.zeros((1, len(FEATURE_COLS)), dtype=np.float32)
  for idx, col in enumerate(FEATURE_COLS):
    val = enriched.get(col, 0.0)
    if col in CATEGORICAL_COLS:
      row_vec[0, idx] = float(CAT_VOCAB[col].get(str(val), 0))
    else:
      row_vec[0, idx] = float(val) if val is not None else 0.0

  anomaly_vec = np.array(
      [[float(enriched.get(c, 0.0) or 0.0) for c in ANOMALY_COLS]],
      dtype=np.float32,
  )

     # 3. Dual ONNX Runtime Inference (Supervised LightGBM + Unsupervised Isolation Forest)
  t_onnx = time.perf_counter()
  lgb_out = LGB_SESSION.run(None, {"float_input": row_vec})[1]
  lgb_prob = (
      float(lgb_out[0][1])
      if isinstance(lgb_out[0], dict)
      else float(np.ravel(lgb_out)[-1])
    )

    # Isolation Forest returns (labels, decision_scores)
  iso_label, iso_score_arr = ISO_SESSION.run(
      None, {"anomaly_input": anomaly_vec}
    )
  is_anomaly = int(np.ravel(iso_label)[0]) == -1
  raw_iso_score = float(np.ravel(iso_score_arr)[0])
  anomaly_boost = (
      THRESHOLDS["anomaly_weight"]
      if is_anomaly
      else max(0.0, -raw_iso_score * 0.1)
    )

  hybrid_score = min(0.9999, lgb_prob + anomaly_boost)
  onnx_ms = (time.perf_counter() - t_onnx) * 1000

  # 4. Business Decision Engine
  if hybrid_score >= THRESHOLDS["block"]:
    decision = "BLOCK"
  elif hybrid_score >= THRESHOLDS["step_up_2fa"]:
    decision = "STEP_UP_2FA"
  else:
    decision = "APPROVE"

  total_ms = (time.perf_counter() - t0) * 1000

  # Record Prometheus Metrics
  TX_COUNTER.labels(decision=decision).inc()
  LATENCY_HIST.observe(total_ms)
  SCORE_HIST.observe(hybrid_score)

  return {
      "transaction_id": tx.transaction_id,
      "uid3": tx.uid3,
      "lgbm_prob": round(lgb_prob, 4),
      "is_anomaly": is_anomaly,
      "hybrid_score": round(hybrid_score, 4),
      "decision": decision,
      "live_tx_count_1h": int(enriched["uid3_tx_count_1h"]),
      "latency_ms": {
          "total": round(total_ms, 2),
          "redis": round(redis_ms, 2),
          "onnx": round(onnx_ms, 2),
      },
  }
