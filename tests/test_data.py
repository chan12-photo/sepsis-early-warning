import pandas as pd
import pytest
from conftest import make_table

from data import LABEL, MEASURED, STATIC, assign_split, read_patient


def test_patients_never_cross_splits_and_hospital_b_is_external():
    table = pd.concat([make_table(100), make_table(20, 1, "B")], ignore_index=True)
    split = pd.Series(assign_split(table))
    assert (split.groupby(table["patient"]).nunique() == 1).all()
    assert set(split[table["hospital"] == "B"]) == {"external"}
    assert set(split[table["hospital"] == "A"]) == {"train", "val", "test"}


def test_reader_rejects_unordered_hours(tmp_path):
    header = "|".join(MEASURED + STATIC + [LABEL])
    row = "|".join(["NaN"] * (len(MEASURED) + len(STATIC) - 1))
    path = tmp_path / "p1.psv"
    path.write_text(f"{header}\n{row}|1|0\n{row}|2|0\n")
    assert len(read_patient(path)) == 2
    path.write_text(f"{header}\n{row}|2|0\n{row}|1|0\n")
    with pytest.raises(ValueError):
        read_patient(path)
