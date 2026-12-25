"""Score the held-out hospital A patients and hospital B once, with bootstrap intervals."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from data import LABEL, ROOT, TABLE, assign_split, patient_starts
from metrics import OPTIMAL, RankMetrics, choose_threshold, patient_weights, utility_gain
from train import RUNS

MODELS = ["icu_hours", "logistic", "xgboost", "lstm", "gru"]
METRICS = ["auroc", "auprc", "utility", "early_auroc", "early_auprc"]
DRAWS = 1000


def before_onset(label, patient):
    """Rows before sepsis onset; drop patients whose onset time cannot be recovered."""
    keep = np.ones(len(label), bool)
    starts = patient_starts(patient)
    for start, end in zip(starts, np.r_[starts[1:], len(label)]):
        y = label[start:end]
        if y[0] == 1:
            keep[start:end] = False
        elif y.any():
            keep[start + np.argmax(y) - OPTIMAL : end] = False
    return keep


class Scorer:
    """All metrics of one score vector under any patient weighting."""

    def __init__(self, label, patient, score, threshold):
        self.rank = RankMetrics(label, score)
        self.early = before_onset(label, patient)
        self.early_rank = RankMetrics(label[self.early], score[self.early])
        gain, best = utility_gain(label, patient)
        self.gain, self.best = np.where(score >= threshold, gain, 0.0), best

    def __call__(self, weight=None):
        early = None if weight is None else weight[self.early]
        w = 1.0 if weight is None else weight
        utility = np.sum(w * self.gain) / np.sum(w * self.best)
        return [*self.rank(weight), utility, *self.early_rank(early)]


def evaluate_part(args):
    """Return per-seed estimates and seed-averaged bootstrap draws for one model and part."""
    label, patient, scores, thresholds = args
    scorers = [Scorer(label, patient, s, t) for s, t in zip(scores, thresholds)]
    point = np.array([scorer() for scorer in scorers])
    rng = np.random.default_rng(0)  # the same patients are drawn for every model
    draws = np.empty((DRAWS, len(METRICS)))
    for i in range(DRAWS):
        weight = patient_weights(patient, rng)
        draws[i] = np.mean([scorer(weight) for scorer in scorers], axis=0)
    return point, draws


def interval(draws):
    return [float(v) for v in np.percentile(draws, [2.5, 97.5], axis=0)]


def main():
    table = pd.read_parquet(TABLE, columns=["hospital", "patient", LABEL])
    split, label = assign_split(table), table[LABEL].to_numpy()
    patient = table["patient"].to_numpy()
    val = split == "val"
    val_gain, _ = utility_gain(label[val], patient[val])
    jobs, keys, thresholds = [], [], {}
    for model in MODELS:
        saved = np.load(RUNS / f"{model}.npz")
        scores = [saved[seed] for seed in saved.files]
        thresholds[model] = [choose_threshold(s[val], val_gain) for s in scores]
        for part in ("test", "external"):
            rows = split == part
            jobs.append((label[rows], patient[rows], [s[rows] for s in scores], thresholds[model]))
            keys.append((model, part))
    with ProcessPoolExecutor(10) as pool:
        done = dict(zip(keys, pool.map(evaluate_part, jobs)))

    result = {"thresholds": thresholds, "metrics": {}, "difference_from_xgboost": {}, "data": {}}
    for part in ("train", "val", "test", "external"):
        rows = split == part
        ever = pd.Series(label[rows]).groupby(patient[rows]).max()
        result["data"][part] = dict(
            patients=len(ever), septic_patients=int(ever.sum()),
            hours=int(rows.sum()), positive_hours=int(label[rows].sum()),
        )
    for (model, part), (point, draws) in done.items():
        result["metrics"].setdefault(part, {})[model] = {
            metric: dict(mean=float(point[:, j].mean()), ci=interval(draws[:, j]),
                         seeds=[float(v) for v in point[:, j]])
            for j, metric in enumerate(METRICS)
        }
        if model in ("lstm", "gru"):
            base_point, base_draws = done["xgboost", part]
            result["difference_from_xgboost"].setdefault(part, {})[model] = {
                metric: dict(mean=float(point[:, j].mean() - base_point[:, j].mean()),
                             ci=interval(draws[:, j] - base_draws[:, j]))
                for j, metric in enumerate(METRICS)
            }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(result, indent=2))
    for part, models in result["metrics"].items():
        for model, values in models.items():
            print(part, model, {m: round(v["mean"], 4) for m, v in values.items()})


if __name__ == "__main__":
    main()
