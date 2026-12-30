"""Monitor de janela com modelo falso e dados sinteticos (sem dataset real)."""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from credito import config
from credito.contract import Status
from credito.modeling import predict_proba
from credito.monitor import DriftMonitor
from credito.observability import configure_logging
from credito.performance import measure


@pytest.fixture
def monitor_parts(clean_frame_factory, stub_model):
    reference = clean_frame_factory(4000, 0)
    monitor = DriftMonitor(
        reference, stub_model, threshold=0.5, window_rows=1500, min_rows=300, min_labeled=300
    )
    return reference, monitor, clean_frame_factory


def _feed(monitor, model, batch, status=Status.PASSED):
    monitor.observe(batch, predict_proba(model, batch), status)


def test_small_window_gives_no_drift_verdict(monitor_parts, stub_model):
    _, monitor, factory = monitor_parts
    _feed(monitor, stub_model, factory(100, 1))
    result = monitor.evaluate()
    assert result.summary is None
    assert result.n_window_rows == 100
    assert not any(a.active for a in result.alerts)


def test_same_distribution_raises_no_alert(monitor_parts, stub_model):
    _, monitor, factory = monitor_parts
    _feed(monitor, stub_model, factory(1000, 1))
    result = monitor.evaluate()
    assert result.summary is not None
    assert result.summary.n_high == 0
    assert not any(a.active for a in result.alerts)


def test_shifted_window_fires_drift_alert(monitor_parts, stub_model):
    _, monitor, factory = monitor_parts
    shifted = factory(1000, 2)
    for col in ("PAY_1", "PAY_2", "PAY_3"):
        shifted[col] = shifted[col] + 3
    _feed(monitor, stub_model, shifted)
    result = monitor.evaluate()
    active = {a.rule for a in result.alerts if a.active}
    assert config.ALERT_DRIFT_HIGH in active
    assert result.summary.n_high >= config.ALERT_MIN_HIGH_PSI_FEATURES


def test_window_is_bounded(monitor_parts, stub_model):
    _, monitor, factory = monitor_parts
    for seed in range(1, 5):
        _feed(monitor, stub_model, factory(1000, seed))
    assert monitor.evaluate().n_window_rows == 1500


def test_blocked_batch_fires_contract_alert_and_stays_out_of_window(monitor_parts, stub_model):
    _, monitor, factory = monitor_parts
    monitor.observe(factory(1000, 1), None, Status.BLOCKED)
    result = monitor.evaluate()
    assert result.n_window_rows == 0
    assert {a.rule for a in result.alerts if a.active} == {config.ALERT_CONTRACT_BLOCK}


def test_labels_only_match_rows_seen_in_the_window(monitor_parts, stub_model):
    _, monitor, factory = monitor_parts
    batch = factory(600, 1)
    _feed(monitor, stub_model, batch)
    labels = pd.Series(batch[config.TARGET_COL].to_numpy(), index=batch[config.ID_COL].to_numpy())
    unknown = pd.Series([1, 0], index=[10_000_001, 10_000_002])
    assert monitor.observe_labels(pd.concat([labels, unknown])) == 600
    assert monitor.observe_labels(unknown) == 0


def test_repeated_labels_do_not_double_count(monitor_parts, stub_model):
    _, monitor, factory = monitor_parts
    batch = factory(600, 1)
    _feed(monitor, stub_model, batch)
    labels = pd.Series(batch[config.TARGET_COL].to_numpy(), index=batch[config.ID_COL].to_numpy())
    monitor.observe_labels(labels)
    monitor.observe_labels(labels)
    assert monitor.evaluate().n_labeled_rows == 600


def test_auc_alert_fires_when_labels_stop_matching_scores(clean_frame_factory, stub_model):
    reference = clean_frame_factory(4000, 0)
    control_batch = clean_frame_factory(2000, 5)
    control = measure(
        control_batch[config.TARGET_COL].to_numpy(),
        predict_proba(stub_model, control_batch),
        0.5,
    )
    monitor = DriftMonitor(
        reference, stub_model, 0.5, control, window_rows=1500, min_rows=300, min_labeled=300
    )
    batch = clean_frame_factory(1200, 6)
    _feed(monitor, stub_model, batch)
    inverted = 1 - batch[config.TARGET_COL].to_numpy()  # relacao X -> y invertida
    monitor.observe_labels(pd.Series(inverted, index=batch[config.ID_COL].to_numpy()))
    result = monitor.evaluate()
    assert result.performance is not None
    assert result.auc_drop is not None and result.auc_drop > config.AUC_DROP_ALERT
    assert config.ALERT_AUC_DROP in {a.rule for a in result.alerts if a.active}


def test_alert_transitions_are_logged_once(monitor_parts, stub_model):
    _, monitor, factory = monitor_parts
    buffer = io.StringIO()
    configure_logging("INFO", buffer)
    monitor.observe(factory(100, 1), None, Status.BLOCKED)
    monitor.evaluate()
    monitor.evaluate()  # sem mudanca de estado: nao repete
    events = [json.loads(line) for line in buffer.getvalue().splitlines()]
    changes = [e for e in events if e["event"] == "alert_changed"]
    assert len(changes) == 1
    assert changes[0]["rule"] == config.ALERT_CONTRACT_BLOCK
    assert changes[0]["active"] is True
    assert changes[0]["level"] == "WARNING"


def test_blocked_batch_never_enters_window_even_if_scores_are_given(monitor_parts, stub_model):
    _, monitor, factory = monitor_parts
    batch = factory(1000, 1)
    monitor.observe(batch, predict_proba(stub_model, batch), Status.BLOCKED)
    assert monitor.evaluate().n_window_rows == 0
