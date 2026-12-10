"""Download and validate the Pima Indians Diabetes dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

EXPECTED_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
]

ALIASES = {
    "preg": "Pregnancies", "pregnancies": "Pregnancies",
    "plas": "Glucose", "glucose": "Glucose",
    "pres": "BloodPressure", "bp": "BloodPressure", "bloodpressure": "BloodPressure",
    "skin": "SkinThickness", "skinthickness": "SkinThickness",
    "insu": "Insulin", "insulin": "Insulin",
    "mass": "BMI", "bmi": "BMI",
    "pedi": "DiabetesPedigreeFunction", "diabetespedigreefunction": "DiabetesPedigreeFunction",
    "age": "Age",
    "class": "Outcome", "outcome": "Outcome", "y": "Outcome",
}

HF_CSV_URL = (
    "https://huggingface.co/datasets/khoaguin/"
    "pima-indians-diabetes-database/resolve/main/diabetes.csv"
)


def _standardize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize field names, labels and numeric dtypes without imputing values."""
    frame = frame.copy()
    renamed = {}
    for col in frame.columns:
        key = str(col).strip().lower().replace("_", "").replace(" ", "")
        if key not in ALIASES:
            raise ValueError(f"Unexpected column in Pima dataset: {col!r}")
        renamed[col] = ALIASES[key]
    frame = frame.rename(columns=renamed)

    missing = set(EXPECTED_COLUMNS) - set(frame.columns)
    extra = set(frame.columns) - set(EXPECTED_COLUMNS)
    if missing or extra:
        raise ValueError(f"Wrong dataset schema. Missing={sorted(missing)}, extra={sorted(extra)}")

    frame = frame[EXPECTED_COLUMNS]
    for col in EXPECTED_COLUMNS[:-1]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    target = frame["Outcome"]
    numeric_target = pd.to_numeric(target, errors="coerce")
    if numeric_target.notna().all():
        frame["Outcome"] = numeric_target.astype("int64")
    else:
        labels = target.astype(str).str.strip().str.lower()
        mapping = {
            "tested_negative": 0, "negative": 0, "no": 0,
            "tested_positive": 1, "positive": 1, "yes": 1,
            "0": 0, "1": 1,
        }
        mapped = labels.map(mapping)
        if mapped.isna().any():
            bad = sorted(labels[mapped.isna()].unique().tolist())
            raise ValueError(f"Unknown target labels: {bad}")
        frame["Outcome"] = mapped.astype("int64")

    if frame[EXPECTED_COLUMNS[:-1]].isna().any().any():
        raise ValueError("Unexpected null values after numeric conversion. Inspect the downloaded file.")
    if not set(frame["Outcome"].unique()).issubset({0, 1}):
        raise ValueError("Outcome must contain only binary labels 0 and 1.")
    if len(frame) != 768:
        raise ValueError(f"Expected 768 rows for OpenML Pima dataset 37, got {len(frame)}.")
    return frame


def fetch_pima() -> tuple[pd.DataFrame, str]:
    """Fetch OpenML data_id=37; use public CSV mirror only as a fallback."""
    errors = []
    try:
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(data_id=37, as_frame=True)
        if getattr(bunch, "frame", None) is not None:
            frame = bunch.frame.copy()
        else:
            frame = bunch.data.copy()
            frame["class"] = bunch.target
        return _standardize_frame(frame), "OpenML dataset 37 (diabetes)"
    except Exception as exc:  # network, parser or service errors: try mirror
        errors.append(f"OpenML: {type(exc).__name__}: {exc}")

    try:
        frame = pd.read_csv(HF_CSV_URL)
        return _standardize_frame(frame), "Hugging Face CSV mirror (khoaguin/pima-indians-diabetes-database)"
    except Exception as exc:
        errors.append(f"Hugging Face mirror: {type(exc).__name__}: {exc}")

    details = "\n - ".join(errors)
    raise RuntimeError(
        "Could not download the Pima dataset. Check your Internet connection and try again.\n"
        "Attempt details:\n - " + details
    )


def download_pima(output_path: Optional[str | Path] = None, force: bool = False) -> pd.DataFrame:
    """Download once and save an unmodified source copy as CSV."""
    if output_path is None:
        output_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "pima_indians_diabetes.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        frame = pd.read_csv(output_path)
        frame = _standardize_frame(frame)
        print(f"Loaded existing raw dataset: {output_path}")
        return frame

    frame, source = fetch_pima()
    frame.to_csv(output_path, index=False)
    print(f"Downloaded from {source}")
    print(f"Saved {len(frame)} rows × {len(frame.columns)} columns to: {output_path}")
    return frame
