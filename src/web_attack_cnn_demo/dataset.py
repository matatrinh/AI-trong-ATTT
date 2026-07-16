from __future__ import annotations

import argparse
import random
from pathlib import Path
from urllib.request import urlretrieve

from .preprocess import split_raw_requests


DATASET_URLS = {
    "normal_train": "https://gitlab.fing.edu.uy/gsi/web-application-attacks-datasets/-/raw/master/csic_2010/normalTrafficTraining.txt",
    "normal_test": "https://gitlab.fing.edu.uy/gsi/web-application-attacks-datasets/-/raw/master/csic_2010/normalTrafficTest.txt",
    "anomaly_test": "https://gitlab.fing.edu.uy/gsi/web-application-attacks-datasets/-/raw/master/csic_2010/anomalousTrafficTest.txt",
}

RAW_FILENAMES = {
    "normal_train": "normalTrafficTraining.txt",
    "normal_test": "normalTrafficTest.txt",
    "anomaly_test": "anomalousTrafficTest.txt",
}


def download_dataset(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for key, url in DATASET_URLS.items():
        path = raw_dir / RAW_FILENAMES[key]
        if path.exists() and path.stat().st_size > 0:
            print(f"exists: {path}")
            continue
        print(f"downloading: {url}")
        urlretrieve(url, path)
        print(f"saved: {path}")


def load_labeled_requests(raw_dir: Path, limit_per_class: int = 0, seed: int = 42) -> tuple[list[str], list[int]]:
    normal_paths = [raw_dir / RAW_FILENAMES["normal_train"], raw_dir / RAW_FILENAMES["normal_test"]]
    anomaly_path = raw_dir / RAW_FILENAMES["anomaly_test"]
    missing = [path for path in [*normal_paths, anomaly_path] if not path.exists()]
    if missing:
        names = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing dataset files: {names}. Run dataset.py --download first.")

    normal: list[str] = []
    for path in normal_paths:
        normal.extend(split_raw_requests(path.read_text(encoding="latin-1", errors="ignore")))
    anomaly = split_raw_requests(anomaly_path.read_text(encoding="latin-1", errors="ignore"))

    rng = random.Random(seed)
    rng.shuffle(normal)
    rng.shuffle(anomaly)
    if limit_per_class and limit_per_class > 0:
        normal = normal[:limit_per_class]
        anomaly = anomaly[:limit_per_class]

    requests = normal + anomaly
    labels = [0] * len(normal) + [1] * len(anomaly)
    combined = list(zip(requests, labels))
    rng.shuffle(combined)
    return [item[0] for item in combined], [item[1] for item in combined]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/load HTTP CSIC 2010 dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    if args.download:
        download_dataset(args.raw_dir)
    requests, labels = load_labeled_requests(args.raw_dir, limit_per_class=3)
    print(f"loaded sample: {len(requests)} requests, labels={labels}")


if __name__ == "__main__":
    main()

