"""Hourly ranking metrics, the Challenge utility score, and patient bootstrap."""

import numpy as np

from data import patient_starts

EARLY, OPTIMAL, LATE = -12, -6, 3
MAX_TP, MIN_FN, FP = 1.0, -2.0, -0.05


def hour_utilities(label, patient):
    """Utility of a positive and of a negative prediction at every hour."""
    label = np.asarray(label)
    positive, negative = np.zeros(len(label)), np.zeros(len(label))
    starts = patient_starts(patient)
    for start, end in zip(starts, np.r_[starts[1:], len(label)]):
        y = label[start:end]
        if not y.any():
            positive[start:end] = FP
            continue
        dt = np.arange(end - start) - (np.argmax(y) - OPTIMAL)  # hours from onset
        before, after = dt <= OPTIMAL, (dt > OPTIMAL) & (dt <= LATE)
        gain = np.maximum(MAX_TP * (dt - EARLY) / (OPTIMAL - EARLY), FP)
        decay = MAX_TP * (LATE - dt) / (LATE - OPTIMAL)
        positive[start:end] = np.where(before, gain, np.where(after, decay, 0.0))
        negative[start:end] = np.where(after, MIN_FN * (dt - OPTIMAL) / (LATE - OPTIMAL), 0.0)
    return positive, negative


def best_actions(label, patient):
    """Predictions that define a normalized utility of 1 in the official scorer."""
    label = np.asarray(label)
    best = np.zeros(len(label), bool)
    starts = patient_starts(patient)
    for start, end in zip(starts, np.r_[starts[1:], len(label)]):
        y = label[start:end]
        if y.any():
            onset = np.argmax(y) - OPTIMAL
            best[start + max(0, onset + EARLY) : min(start + onset + LATE + 1, end)] = True
    return best


def utility_gain(label, patient):
    """Return (gain of alarming at each hour, total gain of the best policy per hour)."""
    positive, negative = hour_utilities(label, patient)
    gain = positive - negative
    return gain, np.where(best_actions(label, patient), gain, 0.0)


def choose_threshold(score, gain):
    """Alarm threshold (score >= threshold) with the highest total utility."""
    order = np.argsort(-score, kind="stable")
    total = np.cumsum(gain[order])
    ordered = score[order]
    last_of_tie = np.r_[ordered[1:] != ordered[:-1], True]
    total = np.where(last_of_tie, total, -np.inf)
    best = int(np.argmax(total))
    return float(ordered[best]) if total[best] > 0 else np.inf


class RankMetrics:
    """AUROC and AUPRC (average precision) that accept row weights, sorted only once."""

    def __init__(self, label, score):
        order = np.argsort(-score, kind="stable")
        self.order, self.label = order, np.asarray(label)[order].astype(float)
        ordered = np.asarray(score)[order]
        self.ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])

    def __call__(self, weight=None):
        w = np.ones(len(self.order)) if weight is None else weight[self.order]
        tp = np.cumsum(w * self.label)[self.ends]
        fp = np.cumsum(w * (1 - self.label))[self.ends]
        tp0, fp0 = np.r_[0.0, tp[:-1]], np.r_[0.0, fp[:-1]]
        auroc = np.sum((fp - fp0) * (tp + tp0) / 2) / (tp[-1] * fp[-1])
        precision = tp / np.maximum(tp + fp, 1e-12)
        auprc = np.sum((tp - tp0) * precision) / tp[-1]
        return auroc, auprc


def patient_weights(patient, rng):
    """Row weights for one bootstrap draw of whole patients."""
    starts = patient_starts(patient)
    lengths = np.diff(np.r_[starts, len(patient)])
    draws = rng.multinomial(len(starts), np.full(len(starts), 1 / len(starts)))
    return np.repeat(draws, lengths).astype(float)
