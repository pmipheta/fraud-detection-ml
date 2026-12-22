"""Optional Postgres monitoring integration test (runs when FRAUD_TEST_POSTGRES_URL is set)."""
from __future__ import annotations

import os

import pytest

from fraud_ml.monitoring import MonitoringStore, create_monitoring_store
from fraud_ml.monitoring_pg import PostgresMonitoringStore

URL = os.getenv("FRAUD_TEST_POSTGRES_URL")


def tx(): return {"Time": 1000.0, "Amount": 100.0, **{f"V{i}": 0.0 for i in range(1, 29)}}
def result(p): return {"model_version": "fraud_risk_v2", "threshold": 0.171511, "fraud_probability": p, "decision": "review" if p >= 0.171511 else "approve", "risk_level": "high" if p >= .5 else "low"}


def test_factory_defaults_to_sqlite():
    assert isinstance(create_monitoring_store(":memory:"), MonitoringStore)


@pytest.mark.skipif(not URL, reason="FRAUD_TEST_POSTGRES_URL not set")
def test_postgres_store_roundtrip_summary_and_feedback():
    import psycopg
    with psycopg.connect(URL) as conn:
        conn.execute("DROP TABLE IF EXISTS predictions CASCADE")
    store = PostgresMonitoringStore(URL)
    assert store.summary()["requests"] == 0
    p1 = store.log_prediction(tx(), result(0.9)); p2 = store.log_prediction(tx(), result(0.1))
    assert p2 > p1
    assert store.summary()["requests"] == 2 and store.summary()["flagged"] == 1
    store.record_label(p1, 1, "chargeback"); store.record_label(p2, 0, "analyst")
    s = store.summary()
    assert s["labeled"] == 2 and s["observed_fraud_rate"] == 0.5
    assert s["labeled_precision"] == 1.0 and s["labeled_recall"] == 1.0
    assert s["calibration_gap"] == pytest.approx(0.0)
    assert store.get_prediction(p1, include_transaction=True)["transaction"]["Amount"] == 100.0
    assert len(store.recent(10)) == 2
    with pytest.raises(ValueError): store.record_label(p1, 2)
    with pytest.raises(KeyError): store.record_label(999999, 1)
    assert isinstance(create_monitoring_store(URL), PostgresMonitoringStore)
