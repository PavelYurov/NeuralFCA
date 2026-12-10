"""Download Pima Indians Diabetes into data/raw/."""
from pathlib import Path
from src.data import download_pima

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "pima_indians_diabetes.csv"

if __name__ == "__main__":
    df = download_pima(DATA_PATH, force=True)
    print("\nDataset shape:", df.shape)
    print("Class counts:")
    print(df["Outcome"].value_counts().sort_index().rename(index={0: "negative (0)", 1: "positive (1)"}))
