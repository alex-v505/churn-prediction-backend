"""Download the raw Telco Customer Churn dataset used as the source of truth for this project.

Source: IBM Telco Customer Churn sample dataset (ICP4D reference implementation).
https://github.com/IBM/telco-customer-churn-on-icp4d
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DEST_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "Telco-Customer-Churn.csv"


def download(url: str = DATASET_URL, dest: Path = DEST_PATH) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"Saved to {dest} ({dest.stat().st_size / 1024:.1f} KB)")
    return dest


if __name__ == "__main__":
    try:
        download()
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to download dataset: {exc}", file=sys.stderr)
        sys.exit(1)
