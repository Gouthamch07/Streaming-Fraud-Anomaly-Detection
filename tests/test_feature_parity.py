import time
import duckdb
import pytest
import redis
from src.serving.app import LiveTransaction, compute_online_redis_features

def test_redis_vs_duckdb_velocity_parity():
  """
    Proves 100% Online/Offline Feature Parity between DuckDB PIT SQL windows
    and live Redis Sorted Set (ZSET) velocity computations.
    """
  r = redis.Redis(host="localhost", port=6379, decode_responses=True)
  test_uid = "test_parity_card_9999"
  r.delete(f"vel:{test_uid}", f"prof:{test_uid}")

  base_ts = 1767225600.0  # 2026-01-01 00:00:00 UTC
  events = [
      # (tx_id, offset_seconds, amount)
      (900001, 0, 50.00),
      (900002, 600, 120.00),  # +10 mins (inside 1h window)
      (900003, 1800, 30.00),  # +30 mins (inside 1h window)
      (900004, 4000, 200.00),  # +66 mins (tx 1 falls out of 1h, stays in 6h/24h)
  ]

  # 1. Compute Online Features via Live Redis Pipeline
  redis_results = {}
  for tx_id, offset, amt in events:
    tx = LiveTransaction(
        transaction_id=tx_id,
        uid3=test_uid,
        event_ts=base_ts + offset,
        features={"transaction_amt": amt, "product_cd": "W"},
    )
    enriched, _ = compute_online_redis_features(tx)
    redis_results[tx_id] = enriched

  # 2. Compute Offline Features via Exact DuckDB PIT Window SQL
  con = duckdb.connect(":memory:")
  con.execute("""
        CREATE TABLE tx_events (
            transaction_id BIGINT,
            uid3 VARCHAR,
            event_ts DOUBLE,
            event_timestamp TIMESTAMP,
            transaction_amt DOUBLE
        )
    """)
  for tx_id, offset, amt in events:
    ts = base_ts + offset
    con.execute(f"""
            INSERT INTO tx_events VALUES (
                {tx_id}, '{test_uid}', {ts},
                TIMESTAMP '2026-01-01 00:00:00' + INTERVAL ({offset}) SECOND,
                {amt}
            )
        """)

  sql_rows = con.execute("""
        SELECT
            transaction_id,
            COUNT(transaction_id) OVER (
                PARTITION BY uid3 ORDER BY event_timestamp
                RANGE BETWEEN INTERVAL '1' HOUR PRECEDING AND INTERVAL '1' SECOND PRECEDING
            ) AS uid3_tx_count_1h,
            COALESCE(SUM(transaction_amt) OVER (
                PARTITION BY uid3 ORDER BY event_timestamp
                RANGE BETWEEN INTERVAL '1' HOUR PRECEDING AND INTERVAL '1' SECOND PRECEDING
            ), 0.0) AS uid3_amt_sum_1h,
            COUNT(transaction_id) OVER (
                PARTITION BY uid3 ORDER BY event_timestamp
                RANGE BETWEEN INTERVAL '24' HOUR PRECEDING AND INTERVAL '1' SECOND PRECEDING
            ) AS uid3_tx_count_24h,
            COALESCE(
                event_ts - LAG(event_ts) OVER (PARTITION BY uid3 ORDER BY event_timestamp),
                -1.0
            ) AS secs_since_last_tx_uid3
        FROM tx_events
        ORDER BY event_timestamp ASC
    """).fetchall()

  # 3. Assert Zero Drift Across All Events
  for tx_id, sql_c1h, sql_s1h, sql_c24h, sql_delta in sql_rows:
    online = redis_results[tx_id]
    assert online["uid3_tx_count_1h"] == sql_c1h, f"1h count mismatch on {tx_id}"
    assert online["uid3_amt_sum_1h"] == pytest.approx(
        sql_s1h
    ), f"1h sum mismatch on {tx_id}"
    assert (
        online["uid3_tx_count_24h"] == sql_c24h
    ), f"24h count mismatch on {tx_id}"
    assert online["secs_since_last_tx_uid3"] == pytest.approx(
        sql_delta
    ), f"delta_t mismatch on {tx_id}"

  # Clean up test keys
  r.delete(f"vel:{test_uid}", f"prof:{test_uid}")
