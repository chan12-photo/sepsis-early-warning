import numpy as np
import pytest
import torch
from conftest import make_table

import rnn
import train
from data import LABEL, assign_split
from evaluate import before_onset


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_risk_does_not_depend_on_later_hours_or_padding(kind):
    torch.manual_seed(0)
    model = rnn.HourlyRNN(kind, 3, 8)
    x = np.random.default_rng(0).normal(size=(30, 3)).astype(np.float32)
    short = rnn.predict(model, x[:10], np.array(["a"] * 10))
    full = rnn.predict(model, x, np.array(["a"] * 30))
    mixed = rnn.predict(model, np.r_[x[:10], x], np.array(["a"] * 10 + ["b"] * 30))
    np.testing.assert_allclose(short, full[:10], atol=1e-6)
    np.testing.assert_allclose(short, mixed[:10], atol=1e-6)


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_network_learns_a_signal_from_earlier_hours(kind):
    rng = np.random.default_rng(0)
    patient = np.repeat(np.arange(200), 12)
    x = rng.normal(size=(2400, 2)).astype(np.float32)
    y = np.repeat(x[::12, 0] > 0.8, 12).astype(int)  # only visible in the first hour
    cut = 1800
    _, auprc = rnn.train(kind, 16, 0.01, 0, (x[:cut], y[:cut], patient[:cut]),
                         (x[cut:], y[cut:], patient[cut:]))
    assert auprc > 0.8


def test_selection_ignores_test_labels(monkeypatch):
    table = make_table(80)
    split = assign_split(table)
    monkeypatch.setattr(train, "SEEDS", range(2))
    before, log = train.run("xgboost", table, split)
    changed = table.copy()
    changed.loc[split == "test", LABEL] = 1 - changed.loc[split == "test", LABEL]
    after, changed_log = train.run("xgboost", changed, split)
    assert log == changed_log and set(before) == {0, 1}
    np.testing.assert_array_equal(before[1], after[1])


def test_before_onset_drops_onset_and_unknown_onsets():
    label = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0])
    patient = np.array(["a"] * 8 + ["b"] * 2 + ["c"] * 3)
    kept = before_onset(label, patient)
    assert kept.tolist() == [True] * 7 + [False] * 3 + [True] * 3
