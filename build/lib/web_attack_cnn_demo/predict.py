from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import torch

from .model import HttpCnn


def load_request(args: argparse.Namespace) -> str:
    if args.request:
        return args.request
    if args.file:
        return Path(args.file).read_text(encoding="latin-1", errors="ignore")
    raise SystemExit("Use --request or --file.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether an HTTP request is anomalous.")
    parser.add_argument("--request")
    parser.add_argument("--file")
    parser.add_argument("--model", type=Path, default=Path("models/http_cnn.pt"))
    parser.add_argument("--vectorizer", type=Path, default=Path("data/processed/bow_vectorizer.joblib"))
    args = parser.parse_args()

    raw_request = load_request(args)
    vectorizer = joblib.load(args.vectorizer)
    checkpoint = torch.load(args.model, map_location="cpu")
    model = HttpCnn(tuple(checkpoint["image_shape"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    features = torch.from_numpy(vectorizer.transform([raw_request]))
    with torch.no_grad():
        probability = torch.sigmoid(model(features)).item()
    label = "anomaly" if probability >= 0.5 else "normal"
    print(f"label={label}")
    print(f"anomaly_probability={probability:.4f}")


if __name__ == "__main__":
    main()

