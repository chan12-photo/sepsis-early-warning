"""Load the raw patient files and split patients."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TABLE = ROOT / "data" / "hourly.parquet"
SPLIT_SEED = 2019

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos",
    "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
    "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb",
    "PTT", "WBC", "Fibrinogen", "Platelets",
]
MEASURED = VITALS + LABS
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
LABEL = "SepsisLabel"


def read_patient(path):
    frame = pd.read_csv(path, sep="|")
    if list(frame.columns) != MEASURED + STATIC + [LABEL]:
        raise ValueError(f"unexpected columns in {path}")
    if (frame["ICULOS"].diff().dropna() <= 0).any():
        raise ValueError(f"hours are not increasing in {path}")
    frame.insert(0, "patient", path.stem)
    return frame


def build_table(raw=RAW, out=TABLE):
    parts = []
    with ProcessPoolExecutor() as pool:
        for hospital in ("A", "B"):
            files = sorted((raw / f"training_set{hospital}").glob("*.psv"))
            frame = pd.concat(pool.map(read_patient, files, chunksize=200), ignore_index=True)
            frame.insert(0, "hospital", hospital)
            parts.append(frame)
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(out)
    return table


def assign_split(table, seed=SPLIT_SEED):
    """Return train/val/test/external per row. Patients never cross splits."""
    septic = table.groupby("patient", sort=True)[LABEL].max()
    hospital = table.groupby("patient", sort=True)["hospital"].first()
    a = septic[hospital == "A"]
    train, rest = train_test_split(a.index.to_numpy(object), test_size=0.30, stratify=a, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=a[rest], random_state=seed)
    split = pd.Series("external", index=septic.index)
    split[train], split[val], split[test] = "train", "val", "test"
    return table["patient"].map(split).to_numpy()


def patient_starts(patient):
    """Index of the first row of each patient. Rows must be grouped by patient."""
    patient = np.asarray(patient)
    return np.flatnonzero(np.r_[True, patient[1:] != patient[:-1]])


if __name__ == "__main__":
    built = build_table()
    print(len(built), "rows,", built["patient"].nunique(), "patients")
