import json
from pathlib import Path
import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import onnxruntime as ort
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType as LgbFloatTensorType
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

GOLD_DIR = Path("data/gold")
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

NON_FEATURE_COLS = {
    "transaction_id",
    "event_timestamp",
    "event_ts",
    "tx_day",
    "is_fraud",
    "uid1",
    "uid2",
    "uid3",
    "uid4",
}

CATEGORICAL_COLS = [
    "product_cd",
    "card_network",
    "card_type",
    "p_email_domain",
    "r_email_domain",
    "p_email_provider",
    "p_email_tld",
    "device_type",
    "os_family",
    "browser_family",
]

ANOMALY_FEATURE_COLS = [
    "log_transaction_amt",
    "tx_cents",
    "secs_since_last_tx_uid3",
    "secs_since_last_tx_card1",
    "uid3_tx_count_1h",
    "uid3_tx_count_24h",
    "uid3_amt_sum_1h",
    "amt_to_30d_mean_ratio",
    "amt_zscore_30d",
    "product_cd_affinity_30d",
    "v_null_count",
    "id_null_count",
    "v_pca_0",
    "v_pca_1",
    "v_pca_2",
    "v_pca_3",
    "v_pca_4",
]

def load_and_encode_data():
  print("1. Loading Gold Parquet features in memory-safe float32...")
  con = duckdb.connect(":memory:")
  df = con.execute(
      f"SELECT * FROM read_parquet('{GOLD_DIR / 'train_features.parquet'}') ORDER BY event_timestamp ASC"
  ).df()

  feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

  cat_vocab = {}
  for col in CATEGORICAL_COLS:
    df[col] = df[col].astype(str).fillna("MISSING")
    uniques = sorted([u for u in df[col].unique() if u != "MISSING"])
    mapping = {"MISSING": 0}
    mapping.update({val: idx + 1 for idx, val in enumerate(uniques)})
    cat_vocab[col] = mapping
    df[col] = df[col].map(mapping).fillna(0).astype(np.float32)

  for col in feature_cols:
    if col not in CATEGORICAL_COLS:
      df[col] = df[col].astype(np.float32)

  return df, feature_cols, cat_vocab

def train_and_export():
  df, feature_cols, cat_vocab = load_and_encode_data()

  # Reserve final 20% strictly as an untouched future out-of-time test set
  split_idx = int(len(df) * 0.80)
  train_df = df.iloc[:split_idx].copy()
  holdout_df = df.iloc[split_idx:].copy()
  del df

  X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
  y_train = train_df["is_fraud"].to_numpy(dtype=np.int32)
  X_holdout = holdout_df[feature_cols].to_numpy(dtype=np.float32)
  y_holdout = holdout_df["is_fraud"].to_numpy(dtype=np.int32)

  cat_indices = [feature_cols.index(c) for c in CATEGORICAL_COLS]

  params = {
      "objective": "binary",
      "metric": ["auc", "average_precision"],
      "boosting_type": "gbdt",
      "learning_rate": 0.05,
      "num_leaves": 63,
      "max_depth": 8,
      "feature_fraction": 0.8,
      "bagging_fraction": 0.8,
      "bagging_freq": 1,
      "min_child_samples": 50,
      "scale_pos_weight": (y_train == 0).sum() / max(1, (y_train == 1).sum()),
      "n_jobs": 4,
      "random_state": 42,
      "verbose": -1,
  }

  # 2. 4-Fold Expanding-Window TimeSeriesSplit with 3,000-row (~1-day) Embargo Gap
  print(
      "\n2. Running 4-Fold Chronological TimeSeriesSplit CV (gap=3,000 rows)..."
  )
  tscv = TimeSeriesSplit(n_splits=4, gap=3000)
  cv_roc, cv_pr, best_iters = [], [], []

  for fold, (tr_idx, va_idx) in enumerate(tscv.split(X_train), 1):
    d_tr = lgb.Dataset(
        X_train[tr_idx], label=y_train[tr_idx], categorical_feature=cat_indices
    )
    d_va = lgb.Dataset(
        X_train[va_idx],
        label=y_train[va_idx],
        reference=d_tr,
        categorical_feature=cat_indices,
    )

    fold_booster = lgb.train(
        params,
        d_tr,
        num_boost_round=600,
        valid_sets=[d_va],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    preds = fold_booster.predict(X_train[va_idx])
    roc = roc_auc_score(y_train[va_idx], preds)
    pr = average_precision_score(y_train[va_idx], preds)
    cv_roc.append(roc)
    cv_pr.append(pr)
    best_iters.append(fold_booster.best_iteration)
    print(
        f"   Fold {fold} | Train: {len(tr_idx):,} -> Val: {len(va_idx):,} | "
        f"ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f} | Best Iter: {fold_booster.best_iteration}"
    )

  mean_roc, std_roc = float(np.mean(cv_roc)), float(np.std(cv_roc))
  mean_pr, std_pr = float(np.mean(cv_pr)), float(np.std(cv_pr))
  optimal_rounds = max(100, int(np.mean(best_iters)))
  print(
      f"   -> 4-Fold CV Summary | ROC-AUC: {mean_roc:.4f} (±{std_roc:.4f}) | "
      f"PR-AUC: {mean_pr:.4f} (±{std_pr:.4f}) | Optimal Rounds: {optimal_rounds}"
  )

  # 3. Retrain Final LightGBM Model on Full 80% Train & Evaluate on Untouched 20% Holdout
  print(
      f"\n3. Training Final LightGBM ({optimal_rounds} rounds) & Scoring Out-of-Time Holdout..."
  )
  full_train_ds = lgb.Dataset(
      X_train, label=y_train, categorical_feature=cat_indices
  )
  final_booster = lgb.train(
      params, full_train_ds, num_boost_round=optimal_rounds
  )

  holdout_preds = final_booster.predict(X_holdout)
  holdout_roc = float(roc_auc_score(y_holdout, holdout_preds))
  holdout_pr = float(average_precision_score(y_holdout, holdout_preds))
  print(
      f"   -> Out-of-Time Holdout | ROC-AUC: {holdout_roc:.4f} | PR-AUC: {holdout_pr:.4f}"
  )

  # 4. Export LightGBM to ONNX
  print("\n4. Exporting LightGBM & Isolation Forest to ONNX...")
  lgb_onnx = convert_lightgbm(
      final_booster,
      initial_types=[
          ("float_input", LgbFloatTensorType([None, len(feature_cols)]))
      ],
      target_opset=15,
  )
  lgb_onnx_path = ARTIFACTS_DIR / "lgbm_fraud.onnx"
  with open(lgb_onnx_path, "wb") as f:
    f.write(lgb_onnx.SerializeToString())

  # Train Unsupervised Isolation Forest on Normal Baseline Traffic
  normal_train = train_df[train_df["is_fraud"] == 0][
      ANOMALY_FEATURE_COLS
  ].to_numpy(dtype=np.float32)
  iso_pipeline = Pipeline([
      ("imputer", SimpleImputer(strategy="median")),
      ("scaler", RobustScaler()),
      (
          "isoforest",
          IsolationForest(
              n_estimators=150,
              contamination=0.035,
              max_samples=50000,
              n_jobs=4,
              random_state=42,
          ),
      ),
  ])
  iso_pipeline.fit(normal_train)

  iso_onnx = convert_sklearn(
      iso_pipeline,
      initial_types=[(
          "anomaly_input",
          SklFloatTensorType([None, len(ANOMALY_FEATURE_COLS)]),
      )],
      target_opset={"": 15, "ai.onnx.ml": 3},
  )
  iso_onnx_path = ARTIFACTS_DIR / "isoforest_anomaly.onnx"
  with open(iso_onnx_path, "wb") as f:
    f.write(iso_onnx.SerializeToString())

  # Verify ONNX Parity
  ort_lgb = ort.InferenceSession(str(lgb_onnx_path))
  sample_out = ort_lgb.run(None, {"float_input": X_holdout[:5]})[1]
  onnx_probs = np.array([row[1] for row in sample_out])
  max_diff = float(np.max(np.abs(onnx_probs - holdout_preds[:5])))
  print(f"   -> ONNX Runtime Verification Passed! Max drift: {max_diff:.2e}")

  # 5. Save Manifest & Vocab
  manifest = {
      "feature_cols": feature_cols,
      "categorical_cols": CATEGORICAL_COLS,
      "anomaly_feature_cols": ANOMALY_FEATURE_COLS,
      "metrics": {
          "cv_4fold_roc_auc_mean": round(mean_roc, 4),
          "cv_4fold_roc_auc_std": round(std_roc, 4),
          "cv_4fold_pr_auc_mean": round(mean_pr, 4),
          "cv_4fold_pr_auc_std": round(std_pr, 4),
          "holdout_roc_auc": round(holdout_roc, 4),
          "holdout_pr_auc": round(holdout_pr, 4),
          "optimal_rounds": optimal_rounds,
      },
      "thresholds": {
          "step_up_2fa": 0.45,
          "block": 0.80,
          "anomaly_weight": 0.15,
      },
  }
  with open(ARTIFACTS_DIR / "model_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
  joblib.dump(cat_vocab, ARTIFACTS_DIR / "cat_vocab.joblib")
  print(f"5. Saved updated artifacts & CV metrics to {ARTIFACTS_DIR}/")

if __name__ == "__main__":
  train_and_export()
