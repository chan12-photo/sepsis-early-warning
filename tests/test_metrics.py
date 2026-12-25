import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from data import LABEL
from metrics import RankMetrics, choose_threshold, patient_weights, utility_gain


def official_utility(label, prediction):
    """Hour-by-hour loop that follows the published scoring rules for one patient."""
    septic, total = label.any(), 0.0
    onset = np.argmax(label) + 6 if septic else np.inf
    for t in range(len(label)):
        if t > onset + 3:
            continue
        if septic and prediction[t]:
            total += max((t - onset + 12) / 6, -0.05) if t <= onset - 6 else (onset + 3 - t) / 9
        elif septic:
            total += 0 if t <= onset - 6 else -2 * (t - onset + 6) / 9
        elif prediction[t]:
            total += -0.05
    return total


def official_normalized(label, prediction, patient):
    seen = best = none = 0.0
    for p in np.unique(patient):
        y, z = label[patient == p], prediction[patient == p]
        ideal = np.zeros(len(y))
        if y.any():
            onset = np.argmax(y) + 6
            ideal[max(0, onset - 12) : min(onset + 4, len(y))] = 1
        seen += official_utility(y, z)
        best += official_utility(y, ideal)
        none += official_utility(y, np.zeros(len(y)))
    return (seen - none) / (best - none)


def test_utility_matches_the_published_rules(table):
    label, patient = table[LABEL].to_numpy(), table["patient"].to_numpy()
    gain, best = utility_gain(label, patient)
    for seed in range(5):
        alarm = np.random.default_rng(seed).random(len(label)) < 0.3
        ours = gain[alarm].sum() / best.sum()
        assert np.isclose(ours, official_normalized(label, alarm, patient))


def test_threshold_is_the_best_cut(table):
    label, patient = table[LABEL].to_numpy(), table["patient"].to_numpy()
    score = np.round(np.random.default_rng(0).random(len(label)) + label * 0.3, 2)
    gain, _ = utility_gain(label, patient)
    chosen = gain[score >= choose_threshold(score, gain)].sum()
    assert np.isclose(chosen, max(gain[score >= t].sum() for t in np.unique(score)))


def test_rank_metrics_match_sklearn_with_ties_and_weights(table):
    label = table[LABEL].to_numpy()
    rng = np.random.default_rng(1)
    score = np.round(rng.random(len(label)) + label * 0.2, 1)
    weight = patient_weights(table["patient"].to_numpy(), rng)
    ours = RankMetrics(label, score)
    for w in (None, weight):
        expected = [f(label, score, sample_weight=w) for f in (roc_auc_score, average_precision_score)]
        np.testing.assert_allclose(ours(w), expected)


def test_bootstrap_keeps_patients_whole(table):
    weight = patient_weights(table["patient"].to_numpy(), np.random.default_rng(2))
    assert (table.assign(w=weight).groupby("patient")["w"].nunique() == 1).all()
