"""Causal inputs: every row uses only that hour and earlier hours of the same patient."""

import numpy as np
import pandas as pd

import data
from data import STATIC

# EtCO2 is never measured in hospital A, so no model can learn it.
MEASURED = [name for name in data.MEASURED if name != "EtCO2"]
VITALS = [name for name in data.VITALS if name != "EtCO2"]
WINDOW = 6
NEVER = 1000.0  # hours since last measurement when there is none


def last_and_gap(table):
    """Last known value and hours since it was measured, per measured variable."""
    group = table["patient"]
    last = table[MEASURED].groupby(group, sort=False).ffill()
    hour = table["ICULOS"].to_numpy(float)[:, None]
    seen = table[MEASURED].notna().to_numpy()
    when = pd.DataFrame(np.where(seen, hour, np.nan), columns=MEASURED)
    when = when.groupby(group.to_numpy(), sort=False).ffill()
    gap = pd.DataFrame(hour - when.to_numpy(), columns=MEASURED).fillna(NEVER)
    return last.reset_index(drop=True), gap


def tabular_features(table):
    table = table.reset_index(drop=True)
    group = table["patient"].to_numpy()
    last, gap = last_and_gap(table)
    count = table[MEASURED].notna().groupby(group, sort=False).cumsum()
    rolling = table[VITALS].groupby(group, sort=False).rolling(WINDOW, min_periods=1)
    parts = [last.add_suffix("_last"), gap.add_suffix("_gap"), count.add_suffix("_count")]
    for name in ("mean", "min", "max"):
        stat = getattr(rolling, name)().reset_index(level=0, drop=True).sort_index()
        parts.append(stat.add_suffix(f"_{name}{WINDOW}"))
    change = last[VITALS] - last[VITALS].groupby(group, sort=False).shift(WINDOW)
    parts.append(change.add_suffix(f"_change{WINDOW}"))
    parts.append(table[STATIC])
    return pd.concat(parts, axis=1).astype(np.float32)


class SequenceScaler:
    """Build recurrent-network inputs, scaled with training patients only."""

    def fit(self, table):
        values = table[MEASURED + STATIC]
        self.mean = values.mean().fillna(0.0)
        self.std = values.std().replace(0.0, 1.0).fillna(1.0)
        return self

    def transform(self, table):
        table = table.reset_index(drop=True)
        last, gap = last_and_gap(table)
        raw = pd.concat([last, table[STATIC]], axis=1)
        scaled = ((raw - self.mean) / self.std).clip(-5, 5).fillna(0.0)
        seen = table[MEASURED].notna()
        gap = np.log1p(gap) / np.log1p(NEVER)
        return np.concatenate([scaled, seen, gap], axis=1).astype(np.float32)
