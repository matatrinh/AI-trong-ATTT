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
    parser = argparse.ArgumentParser(description="Predict CAPEC labels for an HTTP request.")
    parser.add_argument("--request")
    parser.add_argument("--file")
    parser.add_argument("--model", type=Path, default=Path("models/capec_cnn.pt"))
    parser.add_argument("--vectorizer", type=Path, default=Path("data/processed/capec_bow_vectorizer.joblib"))
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    raw_request = load_request(args)
    vectorizer = joblib.load(args.vectorizer)
    checkpoint = torch.load(args.model, map_location="cpu")
    labels = checkpoint["labels"]
    threshold = args.threshold if args.threshold is not None else checkpoint.get("threshold", 0.5)

    model = HttpCnn(tuple(checkpoint["image_shape"]), output_dim=int(checkpoint["output_dim"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    features = torch.from_numpy(vectorizer.transform([raw_request]))
    with torch.no_grad():
        probabilities = torch.sigmoid(model(features)).squeeze(0).numpy()

    ranked = sorted(zip(labels, probabilities), key=lambda item: float(item[1]), reverse=True)
    predicted = [(label, float(prob)) for label, prob in ranked if prob >= threshold]
    if not predicted:
        predicted = [(ranked[0][0], float(ranked[0][1]))]

    print("predicted_labels:")
    for label, probability in predicted:
        print(f"- {label}: {probability:.4f}")
    print("top_scores:")
    for label, probability in ranked[:5]:
        print(f"- {label}: {float(probability):.4f}")


if __name__ == "__main__":
    main()

