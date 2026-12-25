import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import LABEL, MEASURED, STATIC  # noqa: E402


def make_table(patients=40, seed=0, hospital="A"):
    rng = np.random.default_rng(seed)
    parts = []
    for p in range(patients):
        hours = int(rng.integers(8, 40))
        frame = pd.DataFrame(rng.normal(50, 10, (hours, len(MEASURED))), columns=MEASURED)
        frame = frame.mask(rng.random(frame.shape) < 0.6)
        for name in STATIC:
            frame[name] = float(rng.integers(0, 2))
        frame["ICULOS"] = np.arange(1, hours + 1)
        label = np.zeros(hours, int)
        if p % 4 == 0:
            label[int(rng.integers(0, hours)) :] = 1
        frame[LABEL] = label
        frame.insert(0, "patient", f"{hospital}{p:03d}")
        frame.insert(0, "hospital", hospital)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def table():
    return make_table()
