import json
import math
from confluent_kafka import Consumer, Producer
import requests

consumer = Consumer({
    "bootstrap.servers": "localhost:19092",
    "group.id": "fraud-onnx-scorer-v1",
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False,
})
producer = Producer({"bootstrap.servers": "localhost:19092"})
consumer.subscribe(["raw_transactions"])

def sanitize_json_values(obj):
  """Converts non-compliant float NaN/Inf values into JSON-safe None (null)."""
  if isinstance(obj, float):
    return None if (math.isnan(obj) or math.isinf(obj)) else obj
  if isinstance(obj, dict):
    return {k: sanitize_json_values(v) for k, v in obj.items()}
  if isinstance(obj, list):
    return [sanitize_json_values(v) for v in obj]
  return obj

print("Listening for live transactions on Redpanda...")
try:
  while True:
    msg = consumer.poll(1.0)
    if msg is None or msg.error():
      continue

    raw_bytes = msg.value()
    try:
      tx = sanitize_json_values(json.loads(raw_bytes.decode("utf-8")))
      resp = requests.post("http://localhost:8000/score", json=tx, timeout=2.0)
      resp.raise_for_status()
      res = resp.json()

      producer.produce(
          "fraud_decisions", value=json.dumps(res).encode("utf-8")
      )
      producer.flush()
      consumer.commit(msg)

      lat = res["latency_ms"]
      flag = " [ANOMALY]" if res["is_anomaly"] else ""
      print(
          f"TX {res['transaction_id']} | {res['decision']:11s}{flag} | "
          f"Score: {res['hybrid_score']:.3f} (LGBM={res['lgbm_prob']:.3f}) | "
          f"1h_vel={res['live_tx_count_1h']} | "
          f"Total={lat['total']}ms (Redis={lat['redis']}ms, ONNX={lat['onnx']}ms)"
      )
    except Exception as e:
      # Data Engineering Pattern: Route bad/unparseable events to Dead-Letter Queue
      dlq_payload = {
          "error": str(e),
          "raw_event": raw_bytes.decode("utf-8", errors="replace"),
      }
      producer.produce(
          "raw_transactions_dlq", value=json.dumps(dlq_payload).encode("utf-8")
      )
      producer.flush()
      consumer.commit(msg)
      print(f"[DLQ] Routed failed event to raw_transactions_dlq: {e}")

except KeyboardInterrupt:
  consumer.close()
