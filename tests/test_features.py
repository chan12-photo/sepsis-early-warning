import numpy as np
import pandas as pd

from data import MEASURED
from features import NEVER, SequenceScaler, tabular_features


def change_future(table):
    """Replace everything measured after hour 5 of every patient."""
    changed = table.copy()
    changed.loc[changed["ICULOS"] > 5, MEASURED] = 999.0
    return changed, (table["ICULOS"] <= 5).to_numpy()


def test_features_do_not_see_the_future(table):
    changed, past = change_future(table)
    a, b = tabular_features(table)[past], tabular_features(changed)[past]
    pd.testing.assert_frame_equal(a, b)
    scaler = SequenceScaler().fit(table)
    np.testing.assert_array_equal(scaler.transform(table)[past], scaler.transform(changed)[past])


def test_values_do_not_leak_between_patients(table):
    alone = table[table["patient"] == "A003"]
    together = tabular_features(table)[(table["patient"] == "A003").to_numpy()]
    np.testing.assert_allclose(tabular_features(alone).to_numpy(), together.to_numpy(), rtol=1e-5)


def test_last_value_gap_and_window_by_hand(table):
    one = table[table["patient"] == "A001"].head(8).copy()
    one["HR"] = [np.nan, 80, np.nan, np.nan, 90, np.nan, np.nan, np.nan]
    f = tabular_features(one)
    assert f["HR_gap"].tolist() == [NEVER, 0, 1, 2, 0, 1, 2, 3]
    np.testing.assert_array_equal(f["HR_last"], [np.nan, 80, 80, 80, 90, 90, 90, 90])
    assert f["HR_count"].tolist() == [0, 1, 1, 1, 2, 2, 2, 2]
    assert f["HR_mean6"].iloc[6] == 85 and f["HR_mean6"].iloc[7] == 90
    assert f["HR_change6"].iloc[7] == 10
