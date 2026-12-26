from pathlib import Path
import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SILVER_DIR = Path("data/silver")
GOLD_DIR = Path("data/gold")
ARTIFACTS_DIR = Path("artifacts")

GOLD_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def extract_sql_features(
    con: duckdb.DuckDBPyConnection, split: str, temp_parquet: Path
):
  in_pq = SILVER_DIR / f"{split}_events.parquet"
  target_col = "is_fraud," if split == "train" else ""

  # Inspect available columns dynamically (handles id-01 vs id_01 naming across Kaggle mirrors)
  cols = [
      r[0]
      for r in con.execute(
          f"DESCRIBE SELECT * FROM read_parquet('{in_pq}')"
      ).fetchall()
  ]
  v_cols = [c for c in cols if c.startswith("V") and c[1:].isdigit()]
  id_cols = [
      c for c in cols if c.startswith("id_") or c.startswith("id-")
  ]

  v_null_expr = (
      " + ".join(
          [f'CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END' for c in v_cols]
      )
      if v_cols
      else "0"
  )
  id_null_expr = (
      " + ".join(
          [f'CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END' for c in id_cols]
      )
      if id_cols
      else "0"
  )

  # Resolve OS (id_30) and Browser (id_31) column names safely
  os_col = (
      '"id_30"'
      if "id_30" in cols
      else ('"id-30"' if "id-30" in cols else "NULL")
  )
  br_col = (
      '"id_31"'
      if "id_31" in cols
      else ('"id-31"' if "id-31" in cols else "NULL")
  )

  print(f"[{split.upper()}] Running DuckDB Point-in-Time & Domain Feature SQL...")

  con.execute(f"""
        COPY (
            WITH base AS (
                SELECT
                    transaction_id,
                    event_timestamp,
                    EPOCH(event_timestamp) AS event_ts,
                    FLOOR(EPOCH(event_timestamp) / 86400.0) AS tx_day,
                    {target_col}

                    -- 1. Composite User IDs (uid1 - uid4)
                    CONCAT_WS('_', COALESCE(CAST(card1 AS VARCHAR), 'na'), COALESCE(CAST(addr1 AS VARCHAR), 'na')) AS uid1,
                    CONCAT_WS('_',
                        COALESCE(CAST(card1 AS VARCHAR), 'na'),
                        COALESCE(CAST(card2 AS VARCHAR), 'na'),
                        COALESCE(CAST(card3 AS VARCHAR), 'na'),
                        COALESCE(CAST(card5 AS VARCHAR), 'na'),
                        COALESCE(CAST(addr1 AS VARCHAR), 'na')
                    ) AS uid2,
                    CONCAT_WS('_',
                        COALESCE(CAST(card1 AS VARCHAR), 'na'),
                        COALESCE(CAST(card2 AS VARCHAR), 'na'),
                        COALESCE(CAST(card3 AS VARCHAR), 'na'),
                        COALESCE(CAST(card5 AS VARCHAR), 'na'),
                        COALESCE(CAST(addr1 AS VARCHAR), 'na'),
                        COALESCE(CAST(FLOOR(FLOOR(EPOCH(event_timestamp) / 86400.0) - D1) AS VARCHAR), 'na')
                    ) AS uid3,
                    CONCAT_WS('_',
                        COALESCE(CAST(card1 AS VARCHAR), 'na'),
                        COALESCE(CAST(card2 AS VARCHAR), 'na'),
                        COALESCE(CAST(card3 AS VARCHAR), 'na'),
                        COALESCE(CAST(card5 AS VARCHAR), 'na'),
                        COALESCE(CAST(addr1 AS VARCHAR), 'na'),
                        COALESCE(CAST(FLOOR(FLOOR(EPOCH(event_timestamp) / 86400.0) - D1) AS VARCHAR), 'na'),
                        COALESCE(p_email_domain, 'MISSING')
                    ) AS uid4,

                    -- 2. TransactionAmt Decomposition
                    CAST(transaction_amt AS FLOAT) AS transaction_amt,
                    CAST(LN(1.0 + transaction_amt) AS FLOAT) AS log_transaction_amt,
                    CAST(ROUND(transaction_amt - FLOOR(transaction_amt), 2) AS FLOAT) AS tx_cents,
                    CASE WHEN ROUND(transaction_amt - FLOOR(transaction_amt), 2) IN (0.00, 0.95, 0.99) THEN 1 ELSE 0 END AS is_clean_retail_cents,

                    -- 3. Cyclical Time Features
                    CAST(EXTRACT(HOUR FROM event_timestamp) AS INT) AS tx_hour,
                    CAST(EXTRACT(DOW FROM event_timestamp) AS INT) AS tx_dow,

                    -- 4. Core Categorical & Numeric Metadata
                    COALESCE(product_cd, 'MISSING') AS product_cd,
                    has_identity_record,
                    COALESCE(card1, -1) AS card1,
                    COALESCE(card2, -1) AS card2,
                    COALESCE(card_network, 'MISSING') AS card_network,
                    COALESCE(card_type, 'MISSING') AS card_type,
                    COALESCE(addr1, -1) AS addr1,
                    COALESCE(addr2, -1) AS addr2,
                    COALESCE(dist1, -1.0) AS dist1,
                    COALESCE(dist2, -1.0) AS dist2,
                    CAST(COALESCE(dist1, 0.0) / (COALESCE(dist2, 0.0) + 1.0) AS FLOAT) AS dist_ratio,
                    CAST(COALESCE(dist1, 0.0) - COALESCE(dist2, 0.0) AS FLOAT) AS dist_diff,

                    -- 5. D-Column Origin-Date Normalization & Milestone Deltas
                    FLOOR(EPOCH(event_timestamp) / 86400.0) - D1 AS d1_origin,
                    FLOOR(EPOCH(event_timestamp) / 86400.0) - D2 AS d2_origin,
                    FLOOR(EPOCH(event_timestamp) / 86400.0) - D3 AS d3_origin,
                    FLOOR(EPOCH(event_timestamp) / 86400.0) - D4 AS d4_origin,
                    FLOOR(EPOCH(event_timestamp) / 86400.0) - D10 AS d10_origin,
                    FLOOR(EPOCH(event_timestamp) / 86400.0) - D15 AS d15_origin,
                    COALESCE(D1 - D2, -999.0) AS d1_minus_d2,
                    COALESCE(D4 - D15, -999.0) AS d4_minus_d15,

                    -- 6. Email Parsing & Matching
                    COALESCE(p_email_domain, 'MISSING') AS p_email_domain,
                    COALESCE(r_email_domain, 'MISSING') AS r_email_domain,
                    SPLIT_PART(COALESCE(p_email_domain, 'MISSING'), '.', 1) AS p_email_provider,
                    SPLIT_PART(COALESCE(p_email_domain, 'MISSING.na'), '.', 2) AS p_email_tld,
                    CASE WHEN r_email_domain IS NOT NULL THEN 1 ELSE 0 END AS has_recipient_email,
                    CASE WHEN p_email_domain IS NOT NULL AND p_email_domain = r_email_domain THEN 1 ELSE 0 END AS is_same_email_domain,

                    -- 7. Device & OS/Browser Family Extraction
                    COALESCE(device_type, 'MISSING') AS device_type,
                    CASE
                        WHEN LOWER(CAST({os_col} AS VARCHAR)) LIKE '%windows%' THEN 'windows'
                        WHEN LOWER(CAST({os_col} AS VARCHAR)) LIKE '%ios%' THEN 'ios'
                        WHEN LOWER(CAST({os_col} AS VARCHAR)) LIKE '%mac%' THEN 'macos'
                        WHEN LOWER(CAST({os_col} AS VARCHAR)) LIKE '%android%' THEN 'android'
                        WHEN LOWER(CAST({os_col} AS VARCHAR)) LIKE '%linux%' THEN 'linux'
                        ELSE 'MISSING'
                    END AS os_family,
                    CASE
                        WHEN LOWER(CAST({br_col} AS VARCHAR)) LIKE '%chrome%' THEN 'chrome'
                        WHEN LOWER(CAST({br_col} AS VARCHAR)) LIKE '%safari%' THEN 'safari'
                        WHEN LOWER(CAST({br_col} AS VARCHAR)) LIKE '%firefox%' THEN 'firefox'
                        WHEN LOWER(CAST({br_col} AS VARCHAR)) LIKE '%edge%' THEN 'edge'
                        WHEN LOWER(CAST({br_col} AS VARCHAR)) LIKE '%ie%' THEN 'ie'
                        ELSE 'MISSING'
                    END AS browser_family,

                    -- 8. Structural Missingness Counts
                    ({v_null_expr}) AS v_null_count,
                    ({id_null_expr}) AS id_null_count

                FROM read_parquet('{in_pq}')
                WHERE transaction_amt > 0 AND card1 IS NOT NULL
            ),
            windowed AS (
                SELECT
                    *,
                    -- 9. Strict Point-in-Time Velocity & Inter-Transaction Deltas (uid3 & card1)
                    COALESCE(
                        event_ts - LAG(event_ts) OVER (PARTITION BY uid3 ORDER BY event_timestamp),
                        -1.0
                    ) AS secs_since_last_tx_uid3,

                    COALESCE(
                        event_ts - LAG(event_ts) OVER (PARTITION BY card1 ORDER BY event_timestamp),
                        -1.0
                    ) AS secs_since_last_tx_card1,

                    COUNT(transaction_id) OVER (
                        PARTITION BY uid3 ORDER BY event_timestamp
                        RANGE BETWEEN INTERVAL '1' HOUR PRECEDING AND INTERVAL '1' SECOND PRECEDING
                    ) AS uid3_tx_count_1h,

                    COUNT(transaction_id) OVER (
                        PARTITION BY uid3 ORDER BY event_timestamp
                        RANGE BETWEEN INTERVAL '6' HOUR PRECEDING AND INTERVAL '1' SECOND PRECEDING
                    ) AS uid3_tx_count_6h,

                    COUNT(transaction_id) OVER (
                        PARTITION BY uid3 ORDER BY event_timestamp
                        RANGE BETWEEN INTERVAL '24' HOUR PRECEDING AND INTERVAL '1' SECOND PRECEDING
                    ) AS uid3_tx_count_24h,

                    COALESCE(SUM(transaction_amt) OVER (
                        PARTITION BY uid3 ORDER BY event_timestamp
                        RANGE BETWEEN INTERVAL '1' HOUR PRECEDING AND INTERVAL '1' SECOND PRECEDING
                    ), 0.0) AS uid3_amt_sum_1h,

                    COALESCE(SUM(transaction_amt) OVER (
                        PARTITION BY uid3 ORDER BY event_timestamp
                        RANGE BETWEEN INTERVAL '24' HOUR PRECEDING AND INTERVAL '1' SECOND PRECEDING
                    ), 0.0) AS uid3_amt_sum_24h,

                    -- 10. 30-Day Historical Behavioral Baselines (Strict PIT)
                    AVG(transaction_amt) OVER (
                        PARTITION BY uid3 ORDER BY event_timestamp
                        RANGE BETWEEN INTERVAL '30' DAY PRECEDING AND INTERVAL '1' SECOND PRECEDING
                    ) AS uid3_avg_amt_30d,
                    
                    STDDEV_SAMP(transaction_amt) OVER (
                        PARTITION BY uid3 ORDER BY event_timestamp
                        RANGE BETWEEN INTERVAL '30' DAY PRECEDING AND INTERVAL '1' SECOND PRECEDING
                    ) AS uid3_std_amt_30d,
                    COUNT(transaction_id) OVER (
                        PARTITION BY uid3 ORDER BY event_timestamp
                        RANGE BETWEEN INTERVAL '30' DAY PRECEDING AND INTERVAL '1' SECOND PRECEDING
                    ) AS uid3_tx_count_30d,
                    COUNT(transaction_id) OVER (
                        PARTITION BY uid3, product_cd ORDER BY event_timestamp
                        RANGE BETWEEN INTERVAL '30' DAY PRECEDING AND INTERVAL '1' SECOND PRECEDING
                    ) AS uid3_product_cd_count_30d,
                            -- Out-of-character category flag (1 if user has prior history & never bought this ProductCD in 30d)
        CASE
            WHEN COUNT(transaction_id) OVER (
                PARTITION BY uid3 ORDER BY event_timestamp
                RANGE BETWEEN INTERVAL '30' DAY PRECEDING AND INTERVAL '1' SECOND PRECEDING
            ) > 0
            AND COUNT(transaction_id) OVER (
                PARTITION BY uid3, product_cd ORDER BY event_timestamp
                RANGE BETWEEN INTERVAL '30' DAY PRECEDING AND INTERVAL '1' SECOND PRECEDING
            ) = 0
            THEN 1 ELSE 0
        END AS is_new_product_cd_30d
    FROM base
)
SELECT
    *,
    -- Relative Spend & Velocity Deviations
    CASE
        WHEN uid3_avg_amt_30d IS NOT NULL AND uid3_avg_amt_30d > 0
        THEN CAST(transaction_amt / uid3_avg_amt_30d AS FLOAT)
        ELSE 1.0
    END AS amt_to_30d_mean_ratio,
    CASE
        WHEN uid3_avg_amt_30d IS NOT NULL
        THEN CAST(transaction_amt - uid3_avg_amt_30d AS FLOAT)
        ELSE 0.0
    END AS amt_diff_30d_mean,
    CASE
        WHEN uid3_std_amt_30d IS NOT NULL AND uid3_std_amt_30d > 0
        THEN CAST((transaction_amt - uid3_avg_amt_30d) / uid3_std_amt_30d AS FLOAT)
        ELSE 0.0
    END AS amt_zscore_30d,
    CASE
        WHEN uid3_tx_count_30d > 0
        THEN CAST(uid3_product_cd_count_30d AS FLOAT) / CAST(uid3_tx_count_30d AS FLOAT)
        ELSE 1.0
    END AS product_cd_affinity_30d
FROM windowed
ORDER BY event_timestamp ASC
) TO '{temp_parquet}' (FORMAT PARQUET, COMPRESSION 'SNAPPY');
    """)


def add_v_columns_pca(
    con: duckdb.DuckDBPyConnection,
    train_temp: Path,
    test_temp: Path,
    n_components: int = 15,
):
    print(f"[PCA] Fitting {n_components}-component PCA strictly on Train V1..V339...")

    # Identify V columns from Silver Parquet
    cols = [
        r[0]
        for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{SILVER_DIR / 'train_events.parquet'}')"
        ).fetchall()
    ]
    v_cols = sorted(
        [c for c in cols if c.startswith("V") and c[1:].isdigit()],
        key=lambda x: int(x[1:]),
    )
    v_select = ", ".join([f'CAST("{c}" AS FLOAT) AS "{c}"' for c in v_cols])

    # 1. Load Train V-columns in Float32 (~780 MB peak RAM for 590k x 339 float32)
    train_v_df = con.execute(f"""
        SELECT transaction_id, {v_select}
        FROM read_parquet('{SILVER_DIR / 'train_events.parquet'}')
        WHERE transaction_amt > 0 AND card1 IS NOT NULL
        ORDER BY event_timestamp ASC
    """).df()
    train_ids = train_v_df["transaction_id"].values
    X_train_v = train_v_df[v_cols].to_numpy(dtype=np.float32)
    del train_v_df  # Free RAM immediately

    # Fit Imputer + StandardScaler + PCA strictly on Train (zero leakage)
    pca_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "pca",
            PCA(
                n_components=n_components,
                svd_solver="randomized",
                random_state=42,
            ),
        ),
    ])
    train_pca = pca_pipeline.fit_transform(X_train_v).astype(np.float32)
    del X_train_v
    explained = pca_pipeline.named_steps["pca"].explained_variance_ratio_.sum()
    print(
        f"   -> PCA Explained Variance across {len(v_cols)} V-cols: {explained:.2%}"
    )

    # Save PCA artifact for real-time scoring
    joblib.dump(
        {"pipeline": pca_pipeline, "v_cols": v_cols},
        ARTIFACTS_DIR / "v_pca_pipeline.joblib",
    )

    # Write Train PCA table & join with Train SQL features
    pca_col_names = [f"v_pca_{i}" for i in range(n_components)]
    train_pca_df = pd.DataFrame(train_pca, columns=pca_col_names)
    train_pca_df.insert(0, "transaction_id", train_ids)
    train_pca_pq = GOLD_DIR / "_tmp_train_pca.parquet"
    train_pca_df.to_parquet(train_pca_pq, index=False)
    del train_pca_df, train_pca

    con.execute(f"""
        COPY (
            SELECT f.*, p.* EXCLUDE (transaction_id)
            FROM read_parquet('{train_temp}') f
            JOIN read_parquet('{train_pca_pq}') p USING (transaction_id)
            ORDER BY f.event_timestamp ASC
        ) TO '{GOLD_DIR / 'train_features.parquet'}' (FORMAT PARQUET, COMPRESSION 'SNAPPY');
    """)

    # 2. Transform Test V-columns using fitted Train PCA
    print("[PCA] Transforming Test V1..V339 using fitted Train PCA...")
    test_v_df = con.execute(f"""
        SELECT transaction_id, {v_select}
        FROM read_parquet('{SILVER_DIR / 'test_events.parquet'}')
        WHERE transaction_amt > 0 AND card1 IS NOT NULL
        ORDER BY event_timestamp ASC
    """).df()
    test_ids = test_v_df["transaction_id"].values
    X_test_v = test_v_df[v_cols].to_numpy(dtype=np.float32)
    del test_v_df

    test_pca = pca_pipeline.transform(X_test_v).astype(np.float32)
    del X_test_v
    test_pca_df = pd.DataFrame(test_pca, columns=pca_col_names)
    test_pca_df.insert(0, "transaction_id", test_ids)
    test_pca_pq = GOLD_DIR / "_tmp_test_pca.parquet"
    test_pca_df.to_parquet(test_pca_pq, index=False)
    del test_pca_df, test_pca

    con.execute(f"""
        COPY (
            SELECT f.*, p.* EXCLUDE (transaction_id)
            FROM read_parquet('{test_temp}') f
            JOIN read_parquet('{test_pca_pq}') p USING (transaction_id)
            ORDER BY f.event_timestamp ASC
        ) TO '{GOLD_DIR / 'test_features.parquet'}' (FORMAT PARQUET, COMPRESSION 'SNAPPY');
    """)

    # Clean up temporary intermediate files
    for tmp in [train_temp, test_temp, train_pca_pq, test_pca_pq]:
        if tmp.exists():
            tmp.unlink()


def main():
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='2.5GB';")
    con.execute("SET threads=4;")

    train_temp = GOLD_DIR / "_tmp_train_sql.parquet"
    test_temp = GOLD_DIR / "_tmp_test_sql.parquet"

    extract_sql_features(con, "train", train_temp)
    extract_sql_features(con, "test", test_temp)
    add_v_columns_pca(con, train_temp, test_temp, n_components=15)

    for split in ["train", "test"]:
        out_pq = GOLD_DIR / f"{split}_features.parquet"
        row_cnt = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{out_pq}')"
        ).fetchone()[0]
        col_cnt = len(
            con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{out_pq}')"
            ).fetchall()
        )
        print(
            f"DONE -> {out_pq} | Rows: {row_cnt:,} | Total Engineered Features: {col_cnt}"
        )


if __name__ == "__main__":
    main()
