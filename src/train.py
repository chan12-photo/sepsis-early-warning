"""Choose settings on validation data, train every seed, and save scores.

Test and hospital B scores are written without computing any metric on them;
evaluate.py does that once, after every model is fixed.
"""

import argparse
import itertools
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import rnn
from data import LABEL, ROOT, TABLE, assign_split
from features import SequenceScaler, tabular_features
from metrics import RankMetrics

RUNS = ROOT / "runs"
SEEDS = range(5)
LOGISTIC_C = [0.001, 0.01, 0.1, 1.0]
TREES = [dict(max_depth=d, min_child_weight=w) for d, w in itertools.product([4, 6], [1, 20])]
RECURRENT = [dict(hidden=h, lr=r) for h, r in itertools.product([64, 128], [1e-3, 3e-3])]


def clip(x):
    return np.clip(x, -5, 5)


def fit_logistic(c, x, y):
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        FunctionTransformer(clip),
        LogisticRegression(C=c, max_iter=1000),
    )
    return model.fit(x, y)


def fit_trees(params, seed, x, y, x_val, y_val):
    model = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
        eval_metric="aucpr", early_stopping_rounds=50, tree_method="hist",
        random_state=seed, **params,
    )
    return model.fit(x, y, eval_set=[(x_val, y_val)], verbose=False)


def run(name, table, split):
    """Return ({seed: scores for all rows}, settings and their validation AUPRC)."""
    y = table[LABEL].to_numpy()
    train, val = split == "train", split == "val"
    auprc = lambda score: float(RankMetrics(y[val], score[val])()[1])
    if name == "icu_hours":
        return {0: table["ICULOS"].to_numpy(np.float32)}, {}

    if name in ("logistic", "xgboost"):
        x = tabular_features(table).to_numpy()
        if name == "logistic":
            settings = LOGISTIC_C
            fit = lambda setting, seed: fit_logistic(setting, x[train], y[train])
        else:
            settings = TREES
            fit = lambda setting, seed: fit_trees(setting, seed, x[train], y[train], x[val], y[val])
        score = lambda model: model.predict_proba(x)[:, 1].astype(np.float32)
    else:
        x = SequenceScaler().fit(table[train]).transform(table)
        patient = table["patient"].to_numpy()
        part = lambda rows: (x[rows], y[rows], patient[rows])
        settings = RECURRENT
        fit = lambda setting, seed: rnn.train(
            name, setting["hidden"], setting["lr"], seed, part(train), part(val)
        )[0]
        score = lambda model: rnn.predict(model, x, patient)

    searched = [score(fit(setting, 0)) for setting in settings]
    found = [auprc(s) for s in searched]
    best = int(np.argmax(found))
    log = {"settings": settings, "val_auprc": found, "chosen": settings[best]}
    scores = {0: searched[best]}
    if name != "logistic":  # logistic regression has no training randomness
        for seed in list(SEEDS)[1:]:
            scores[seed] = score(fit(settings[best], seed))
    log["val_auprc_by_seed"] = {s: auprc(v) for s, v in scores.items()}
    return scores, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["icu_hours", "logistic", "xgboost", "lstm", "gru"])
    name = parser.parse_args().model
    table = pd.read_parquet(TABLE)
    scores, log = run(name, table, assign_split(table))
    RUNS.mkdir(exist_ok=True)
    np.savez(RUNS / f"{name}.npz", **{str(seed): value for seed, value in scores.items()})
    (RUNS / f"{name}.json").write_text(json.dumps(log, indent=2))
    print(name, json.dumps(log))
