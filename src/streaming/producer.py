import json
import time
from confluent_kafka import Producer
import duckdb
import numpy as np

producer = Producer({"bootstrap.servers": "localhost:19092"})


def stream_test_transactions(limit=1000, delay_sec=0.02):
  con = duckdb.connect(":memory:")
  df = con.execute(f"""
        SELECT * EXCLUDE (event_timestamp)
        FROM read_parquet('data/gold/test_features.parquet')
        ORDER BY event_timestamp ASC
        LIMIT {limit}
    """).df()

  # Replace NaN / Inf with None so json.dumps outputs strict RFC-compliant JSON
  df = df.replace([np.inf, -np.inf], np.nan)
  df = df.astype(object).where(df.notna(), None)
  records = df.to_dict(orient="records")

  for rec in records:
    tx_id = int(rec["transaction_id"])
    uid3 = str(rec["uid3"])
    event_ts = float(rec["event_ts"])

    payload = {
        "transaction_id": tx_id,
        "uid3": uid3,
        "event_ts": event_ts,
        "features": rec,
    }
    producer.produce(
        topic="raw_transactions",
        key=uid3.encode("utf-8"),  # Guarantees strict per-user ordering
        value=json.dumps(payload, allow_nan=False).encode("utf-8"),
    )
    producer.poll(0)
    time.sleep(delay_sec)

  producer.flush()
  print(
      f"Streamed {len(records):,} unseen test transactions to Redpanda topic"
      " 'raw_transactions'."
  )


if __name__ == "__main__":
  stream_test_transactions()
