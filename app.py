import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

DEBUG = True

def loadData(input_file: Path):
    df = pd.read_csv(input_file)

    if DEBUG:
        print(f"Dataset: {input_file}")
        print(f"Unprocessed Data: {df}")


def main() -> None:
    # Check if dataset dir exists else create directory
    DATA_DIR.mkdir(exist_ok=True)
    RAW_DATA_DIR.mkdir(exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(exist_ok=True)

    loadData(RAW_DATA_DIR / "processed_data.csv")


if __name__ == "__main__":
    main()
