"""Guard the synthetic supervised input schema against accidental feature additions."""
from pathlib import Path

import pandas as pd


DATA = Path(__file__).resolve().parents[1] / "network_kpi_logs.csv"
EXPECTED_TELEMETRY = {
    "latency_ms", "packet_loss_pct", "cpu_usage_pct", "memory_usage_pct",
    "auth_failures", "vpn_sessions", "firewall_blocks", "alarm_count",
    "throughput_mbps",
}


def test_synthetic_schema_requires_review_of_new_predictors():
    # The training script drops only timestamp and incident, so an unexpected
    # column would otherwise silently become a predictor.
    columns = set(pd.read_csv(DATA, nrows=0).columns)
    assert columns == EXPECTED_TELEMETRY | {"timestamp", "incident"}


def test_synthetic_target_is_binary_and_complete():
    labels = pd.read_csv(DATA, usecols=["incident"])["incident"]
    assert not labels.isna().any()
    assert set(labels.unique()) == {0, 1}
