from pathlib import Path
import duckdb

RAW_DIR = Path("data/raw")
BRONZE_DIR = Path("data/bronze")
SILVER_DIR = Path("data/silver")

BRONZE_DIR.mkdir(parents=True, exist_ok=True)
SILVER_DIR.mkdir(parents=True, exist_ok=True)


def run_ingestion():
  # Cap DuckDB memory at 2GB so your 8GB M1 stays snappy
  con = duckdb.connect(database=":memory:")
  con.execute("SET memory_limit='2GB';")
  con.execute("SET threads=4;")

  print("1. Converting raw CSVs to Bronze Parquet...")
  for table in [
      "train_transaction",
      "train_identity",
      "test_transaction",
      "test_identity",
  ]:
    csv_path = RAW_DIR / f"{table}.csv"
    pq_path = BRONZE_DIR / f"{table}.parquet"
    if not csv_path.exists():
      raise FileNotFoundError(f"Missing {csv_path}. Place CSVs in data/raw/")

    con.execute(f"""
            COPY (SELECT * FROM read_csv_auto('{csv_path}', sample_size=20000))
            TO '{pq_path}' (FORMAT PARQUET, COMPRESSION 'SNAPPY');
        """)
    print(f"   -> Saved {pq_path}")

  print("2. Building Silver Enriched Events (Left Join + Timestamp Mapping)...")
  for split in ["train", "test"]:
    tx_pq = BRONZE_DIR / f"{split}_transaction.parquet"
    id_pq = BRONZE_DIR / f"{split}_identity.parquet"
    out_pq = SILVER_DIR / f"{split}_events.parquet"

    # Anchor TransactionDT (seconds) to a realistic 2026 timestamp
    # Create a surrogate entity key `card_user_id` for stateful velocity windows
    con.execute(f"""
            COPY (
                SELECT
                    t.TransactionID AS transaction_id,
                    TIMESTAMP '2026-01-01 00:00:00' + INTERVAL (t.TransactionDT) SECOND AS event_timestamp,
                    DATE_TRUNC('day', TIMESTAMP '2026-01-01 00:00:00' + INTERVAL (t.TransactionDT) SECOND) AS event_date,
                    CONCAT_WS('_', COALESCE(CAST(t.card1 AS VARCHAR), 'na'),
                                   COALESCE(CAST(t.card2 AS VARCHAR), 'na'),
                                   COALESCE(CAST(t.addr1 AS VARCHAR), 'na')) AS user_card_id,
                    t.TransactionAmt AS transaction_amt,
                    t.ProductCD AS product_cd,
                    t.card4 AS card_network,
                    t.card6 AS card_type,
                    t.P_emaildomain AS p_email_domain,
                    t.R_emaildomain AS r_email_domain,
                    i.DeviceType AS device_type,
                    i.DeviceInfo AS device_info,
                    CASE WHEN i.TransactionID IS NOT NULL THEN 1 ELSE 0 END AS has_identity_record,
                    i.* EXCLUDE (TransactionID, DeviceType, DeviceInfo),
                    { 't.isFraud AS is_fraud,' if split == 'train' else '' }
                    t.* EXCLUDE (TransactionID, TransactionDT, TransactionAmt, ProductCD, card4, card6, P_emaildomain, R_emaildomain { ', isFraud' if split == 'train' else '' })
                FROM read_parquet('{tx_pq}') t
                LEFT JOIN read_parquet('{id_pq}') i
                    ON t.TransactionID = i.TransactionID
                ORDER BY event_timestamp ASC
            ) TO '{out_pq}' (FORMAT PARQUET, COMPRESSION 'SNAPPY');
        """)
    row_count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{out_pq}')"
    ).fetchone()[0]
    print(f"   -> Built {out_pq} ({row_count:,} rows)")


if __name__ == "__main__":
  run_ingestion()