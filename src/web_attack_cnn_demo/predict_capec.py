from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import torch

from .model import HttpCnn


def load_request(args: argparse.Namespace) -> str:
    """Nhận request từ command line hoặc đọc từ file raw HTTP."""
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

    # Load vectorizer đã fit lúc train. Nếu dùng vectorizer khác, thứ tự token
    # sẽ lệch và model dự đoán sai.
    vectorizer = joblib.load(args.vectorizer)

    # Checkpoint chứa trọng số model + metadata như image_shape, labels, threshold.
    checkpoint = torch.load(args.model, map_location="cpu")
    labels = checkpoint["labels"]
    threshold = args.threshold if args.threshold is not None else checkpoint.get("threshold", 0.5)

    # Tạo lại đúng kiến trúc CNN rồi nạp trọng số đã train.
    model = HttpCnn(tuple(checkpoint["image_shape"]), output_dim=int(checkpoint["output_dim"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Biến request mới thành ảnh Bag-of-Words giống lúc train.
    features = torch.from_numpy(vectorizer.transform([raw_request]))
    with torch.no_grad():
        # Sigmoid đổi logits thành xác suất độc lập cho từng nhãn CAPEC.
        probabilities = torch.sigmoid(model(features)).squeeze(0).numpy()

    # In các nhãn vượt threshold và top 5 nhãn có xác suất cao nhất để dễ giải thích.
    ranked = sorted(zip(labels, probabilities), key=lambda item: float(item[1]), reverse=True)
    predicted = [(label, float(prob)) for label, prob in ranked if prob >= threshold]
    if not predicted:
        # Nếu không nhãn nào vượt threshold, vẫn in nhãn có xác suất cao nhất.
        predicted = [(ranked[0][0], float(ranked[0][1]))]

    print("predicted_labels:")
    for label, probability in predicted:
        print(f"- {label}: {probability:.4f}")
    print("top_scores:")
    for label, probability in ranked[:5]:
        print(f"- {label}: {float(probability):.4f}")


if __name__ == "__main__":
    main()
