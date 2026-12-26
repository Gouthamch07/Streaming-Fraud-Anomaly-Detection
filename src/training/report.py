import json
from pathlib import Path
import duckdb
import joblib
import numpy as np
import onnxruntime as ort

GOLD_DIR = Path("data/gold")
ARTIFACTS_DIR = Path("artifacts")


def evaluate_business_impact():
  with open(ARTIFACTS_DIR / "model_manifest.json") as f:
    manifest = json.load(f)

  feature_cols = manifest["feature_cols"]
  cat_cols = set(manifest["categorical_cols"])
  anomaly_cols = manifest["anomaly_feature_cols"]
  thresholds = manifest["thresholds"]
  cat_vocab = joblib.load(ARTIFACTS_DIR / "cat_vocab.joblib")

  lgb_sess = ort.InferenceSession(str(ARTIFACTS_DIR / "lgbm_fraud.onnx"))
  iso_sess = ort.InferenceSession(
      str(ARTIFACTS_DIR / "isoforest_anomaly.onnx")
  )

  # Load the exact same 20% future validation set used during training
  con = duckdb.connect(":memory:")
  df = con.execute(
      f"SELECT * FROM read_parquet('{GOLD_DIR / 'train_features.parquet'}') ORDER BY event_timestamp ASC"
  ).df()

  val_df = df.iloc[int(len(df) * 0.80) :].copy()
  del df

  # Encode features identically to live FastAPI serving
  X_val = np.zeros((len(val_df), len(feature_cols)), dtype=np.float32)
  for idx, col in enumerate(feature_cols):
    if col in cat_cols:
      X_val[:, idx] = (
          val_df[col]
          .astype(str)
          .fillna("MISSING")
          .map(cat_vocab[col])
          .fillna(0)
          .to_numpy(dtype=np.float32)
      )
    else:
      X_val[:, idx] = val_df[col].fillna(0.0).to_numpy(dtype=np.float32)

  X_anom = val_df[anomaly_cols].fillna(0.0).to_numpy(dtype=np.float32)
  y_true = val_df["is_fraud"].to_numpy(dtype=np.int32)
  amounts = val_df["transaction_amt"].to_numpy(dtype=np.float64)

  # Batch score through ONNX Runtime
  lgb_out = lgb_sess.run(None, {"float_input": X_val})[1]
  lgb_probs = np.array([row[1] for row in lgb_out], dtype=np.float32)

  iso_labels, iso_scores = iso_sess.run(None, {"anomaly_input": X_anom})
  is_anom = np.ravel(iso_labels) == -1
  raw_iso = np.ravel(iso_scores)
  anom_boost = np.where(
      is_anom, thresholds["anomaly_weight"], np.maximum(0.0, -raw_iso * 0.1)
  )

  hybrid_scores = np.minimum(0.9999, lgb_probs + anom_boost)

  # Apply Bouncer Decisions
  decisions = np.where(
      hybrid_scores >= thresholds["block"],
      "BLOCK",
      np.where(
          hybrid_scores >= thresholds["step_up_2fa"], "STEP_UP_2FA", "APPROVE"
      ),
  )

  fraud_mask = y_true == 1
  legit_mask = y_true == 0

  total_fraud_tx = int(fraud_mask.sum())
  total_legit_tx = int(legit_mask.sum())
  total_fraud_dollars = float(amounts[fraud_mask].sum())

  caught_block = int((fraud_mask & (decisions == "BLOCK")).sum())
  caught_2fa = int((fraud_mask & (decisions == "STEP_UP_2FA")).sum())
  missed_fraud = int((fraud_mask & (decisions == "APPROVE")).sum())

  dollars_stopped = float(amounts[fraud_mask & (decisions != "APPROVE")].sum())
  dollars_missed = float(amounts[fraud_mask & (decisions == "APPROVE")].sum())

  legit_approved = int((legit_mask & (decisions == "APPROVE")).sum())
  legit_2fa = int((legit_mask & (decisions == "STEP_UP_2FA")).sum())
  legit_blocked = int((legit_mask & (decisions == "BLOCK")).sum())

  print("\n" + "=" * 65)
  print("BUSINESS IMPACT REPORT (OUT-OF-TIME VALIDATION)")
  print("=" * 65)
  print(
      f"Total Future Transactions Evaluated: {len(val_df):,} (~1.2 months of traffic)"
  )
  print(
      f"  • Real Fraud Attacks:     {total_fraud_tx:,} (${total_fraud_dollars:,.2f} stolen volume)"
  )
  print(f"  • Normal Shoppers:        {total_legit_tx:,}\n")

  print("1. HOW WELL DID WE CATCH THIEVES? (FRAUD RECALL)")
  print(
      f"  • Auto-Blocked Immediately:        {caught_block:,} ({caught_block/total_fraud_tx:.1%})"
  )
  print(
      f"  • Stopped with 2FA Text Challenge: {caught_2fa:,} ({caught_2fa/total_fraud_tx:.1%})"
  )
  print(
      f"  -> TOTAL FRAUD CAUGHT:             {caught_block + caught_2fa:,} / {total_fraud_tx:,} ({(caught_block + caught_2fa)/total_fraud_tx:.1%})"
  )
  print(
      f"  -> Fraud Dollars Prevented:        ${dollars_stopped:,.2f} / ${total_fraud_dollars:,.2f} ({dollars_stopped/total_fraud_dollars:.1%})\n"
  )

  print("2. DID WE ANNOY NORMAL CUSTOMERS? (CUSTOMER EXPERIENCE)")
  print(
      f"  • Smooth Instant Approval:         {legit_approved:,} / {total_legit_tx:,} ({legit_approved/total_legit_tx:.1%})"
  )
  print(
      f"  • Asked for Quick 2FA Code:        {legit_2fa:,} ({legit_2fa/total_legit_tx:.1%})"
  )
  print(
      f"  • Wrongly Blocked (False Decline): {legit_blocked:,} ({legit_blocked/total_legit_tx:.1%})"
  )
  print("=" * 65 + "\n")


if __name__ == "__main__":
  evaluate_business_impact()
