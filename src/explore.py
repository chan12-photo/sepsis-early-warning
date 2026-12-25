"""Exploratory, validation patients only: why does XGBoost beat the recurrent networks?

Written after the final scores were seen. Nothing here changes a model or a reported score.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import LABEL, ROOT, TABLE, assign_split
from features import MEASURED, SequenceScaler, tabular_features
from metrics import RankMetrics
from train import RUNS, fit_trees


def main():
    table = pd.read_parquet(TABLE)
    split = assign_split(table)
    table = table[split != "external"].reset_index(drop=True)
    split = split[split != "external"]
    y = table[LABEL].to_numpy()
    train, val = split == "train", split == "val"
    features = tabular_features(table)
    names = features.columns
    summary = [c for c in names if c.endswith(("6", "_count"))]
    timing = [c for c in names if c.endswith(("_gap", "_count"))]
    sequence = pd.DataFrame(SequenceScaler().fit(table[train]).transform(table))
    icu_hours = sequence.columns[len(MEASURED) + 5]
    inputs = {
        "all features": features,
        "same hourly inputs as LSTM/GRU": sequence,
        "without 6-hour summaries and counts": features.drop(columns=summary),
        "without measurement timing": features.drop(columns=timing),
        "without ICU hours": features.drop(columns="ICULOS"),
        "same hourly inputs, without ICU hours": sequence.drop(columns=icu_hours),
    }
    chosen = json.loads((RUNS / "xgboost.json").read_text())["chosen"]
    jobs = [(name, seed) for name in inputs for seed in range(3)]

    def fit(job):
        name, seed = job
        x = inputs[name].to_numpy()
        model = fit_trees({**chosen, "n_jobs": 3}, seed, x[train], y[train], x[val], y[val])
        return float(RankMetrics(y[val], model.predict_proba(x[val])[:, 1])()[1])

    with ThreadPoolExecutor(4) as pool:
        scores = list(pool.map(fit, jobs))
    result = {"xgboost_inputs_val_auprc": {}, "train_and_val_auprc": {}}
    for (name, _), score in zip(jobs, scores):
        result["xgboost_inputs_val_auprc"].setdefault(name, []).append(score)
    rows = assign_split(pd.read_parquet(TABLE, columns=["hospital", "patient", LABEL])) != "external"
    for model in ("logistic", "xgboost", "lstm", "gru"):
        saved = np.load(RUNS / f"{model}.npz")
        result["train_and_val_auprc"][model] = [
            float(np.mean([RankMetrics(y[part], saved[s][rows][part])()[1] for s in saved.files]))
            for part in (train, val)
        ]
    (ROOT / "results" / "exploration.json").write_text(json.dumps(result, indent=2))
    for name, values in result["xgboost_inputs_val_auprc"].items():
        print(f"{np.mean(values):.4f}  {min(values):.4f}-{max(values):.4f}  {name}")
    print(result["train_and_val_auprc"])


if __name__ == "__main__":
    main()
