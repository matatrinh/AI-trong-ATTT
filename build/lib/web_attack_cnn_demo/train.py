from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import download_dataset, load_labeled_requests
from .model import HttpCnn
from .preprocess import BowImageVectorizer


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | list[list[int]]]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_tpr": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tnr": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN for web attack detection.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--limit-per-class", type=int, default=5000, help="0 means use all data.")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--image-width", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.download:
        download_dataset(args.raw_dir)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    requests, labels = load_labeled_requests(args.raw_dir, args.limit_per_class, args.seed)
    train_req, test_req, y_train, y_test = train_test_split(
        requests,
        np.asarray(labels, dtype=np.float32),
        test_size=0.30,
        random_state=args.seed,
        stratify=labels,
    )

    vectorizer = BowImageVectorizer(vocab_size=args.vocab_size, image_width=args.image_width).fit(train_req)
    x_train = vectorizer.transform(train_req)
    x_test = vectorizer.transform(test_req)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HttpCnn(vectorizer.image_shape).to(device)
    criterion = nn.BCEWithLogitsLoss()
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(features), targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(x_test).to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
        y_pred = (probs >= 0.5).astype(np.int64)
        metrics = compute_metrics(y_test.astype(np.int64), y_pred)
        metrics["loss"] = float(np.mean(losses))
        history.append({k: v for k, v in metrics.items() if isinstance(v, float)})
        print(
            f"epoch={epoch:02d} loss={metrics['loss']:.4f} "
            f"acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
            f"precision={metrics['precision']:.4f} recall={metrics['recall_tpr']:.4f}"
        )

    checkpoint = {
        "model_state": model.state_dict(),
        "image_shape": vectorizer.image_shape,
        "vocab_size": vectorizer.vocab_size,
        "image_width": vectorizer.image_width,
    }
    torch.save(checkpoint, args.model_dir / "http_cnn.pt")
    joblib.dump(vectorizer, args.processed_dir / "bow_vectorizer.joblib")

    report = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "final_metrics": metrics,
        "history": history,
    }
    (args.report_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved model: {args.model_dir / 'http_cnn.pt'}")
    print(f"saved vectorizer: {args.processed_dir / 'bow_vectorizer.joblib'}")
    print(f"saved report: {args.report_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
