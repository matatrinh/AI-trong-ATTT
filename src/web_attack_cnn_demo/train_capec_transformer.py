from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .preprocess import extract_url_and_payload
from .srbh_dataset import LABEL_COLUMNS, SRBH_FILENAME, download_srbh, load_srbh_requests


def import_transformers() -> tuple[Any, Any]:
    """Import Hugging Face only for this Transformer experiment."""
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing transformer dependencies. Install them with:\n"
            "python -m pip install -r requirements-transformer.txt"
        ) from exc
    return AutoModelForSequenceClassification, AutoTokenizer


class CapecTransformerDataset(Dataset[dict[str, torch.Tensor]]):
    """Dataset cho BERT/DistilBERT/SecBERT.

    Khác với BoW+CNN:
    - BoW+CNN tự tách token rồi tạo ma trận 2D.
    - Transformer dùng tokenizer đi kèm checkpoint, ví dụ tokenizer của
      distilbert-base-uncased hoặc SecBERT.
    """

    def __init__(
        self,
        requests: list[str],
        labels: np.ndarray | None,
        tokenizer: Any,
        max_length: int,
        url_payload_only: bool,
    ) -> None:
        self.requests = requests
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.url_payload_only = url_payload_only

    def __len__(self) -> int:
        return len(self.requests)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # Mặc định vẫn bám bài báo gốc: chỉ lấy method + URL + payload/body.
        # Nếu muốn thử thêm header thì chạy với --no-url-payload-only.
        text = extract_url_and_payload(self.requests[index]) if self.url_payload_only else self.requests[index]
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        if self.labels is not None:
            item["labels"] = torch.from_numpy(self.labels[index]).float()
        return item


def compute_multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | dict[str, float]]:
    """Metric giống train_capec.py để so sánh công bằng với BoW+CNN."""
    per_label_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    return {
        "exact_match_accuracy": float(np.mean(np.all(y_true == y_pred, axis=1))),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_label_f1": {label: float(score) for label, score in zip(LABEL_COLUMNS, per_label_f1)},
    }


def train(args: argparse.Namespace) -> None:
    AutoModelForSequenceClassification, AutoTokenizer = import_transformers()

    if args.download:
        download_srbh(args.raw_dir)

    requests, labels = load_srbh_requests(
        args.raw_dir / SRBH_FILENAME,
        limit=args.limit,
        seed=args.seed,
        attack_only=args.attack_only,
    )
    y = np.asarray(labels, dtype=np.float32)
    train_req, test_req, y_train, y_test = train_test_split(
        requests,
        y,
        test_size=0.30,
        random_state=args.seed,
    )

    # Đây là chỗ đổi BERT/SecBERT/DistilBERT:
    # --model-name distilbert-base-uncased
    # --model-name bert-base-uncased
    # --model-name <checkpoint SecBERT trên Hugging Face>
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_dataset = CapecTransformerDataset(train_req, y_train, tokenizer, args.max_length, args.url_payload_only)
    test_dataset = CapecTransformerDataset(test_req, y_test, tokenizer, args.max_length, args.url_payload_only)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    id2label = {idx: label for idx, label in enumerate(LABEL_COLUMNS)}
    label2id = {label: idx for idx, label in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_COLUMNS),
        # Quan trọng: bật multi-label để Hugging Face dùng BCEWithLogitsLoss.
        # Đây là cùng loại loss với train_capec.py, chỉ khác backbone là Transformer.
        problem_type="multi_label_classification",
        id2label=id2label,
        label2id=label2id,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    history: list[dict[str, float]] = []
    final_metrics: dict[str, Any] = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            losses.append(float(output.loss.detach().cpu()))

        model.eval()
        true_batches: list[np.ndarray] = []
        prediction_batches: list[np.ndarray] = []
        with torch.no_grad():
            for batch in test_loader:
                labels_batch = batch.pop("labels").numpy().astype(np.int64)
                batch = {key: value.to(device) for key, value in batch.items()}
                probabilities = torch.sigmoid(model(**batch).logits).cpu().numpy()
                prediction_batches.append((probabilities >= args.threshold).astype(np.int64))
                true_batches.append(labels_batch)

        y_true = np.concatenate(true_batches)
        y_pred = np.concatenate(prediction_batches)
        final_metrics = compute_multilabel_metrics(y_true, y_pred)
        final_metrics["loss"] = float(np.mean(losses))
        history.append({key: value for key, value in final_metrics.items() if isinstance(value, float)})
        print(
            f"epoch={epoch:02d} loss={final_metrics['loss']:.4f} "
            f"micro_f1={final_metrics['micro_f1']:.4f} macro_f1={final_metrics['macro_f1']:.4f} "
            f"exact={final_metrics['exact_match_accuracy']:.4f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    metadata = {
        "task": "srbh_capec_transformer_multilabel",
        "labels": LABEL_COLUMNS,
        "model_name": args.model_name,
        "max_length": args.max_length,
        "url_payload_only": args.url_payload_only,
        "threshold": args.threshold,
    }
    (args.output_dir / "capec_transformer_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # argparse stores the selected subcommand handler in args.func. It is a
    # Python function, so omit it when serializing the experiment configuration.
    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "func"
    }
    report = {
        "args": serializable_args,
        "final_metrics": final_metrics,
        "history": history,
        "metadata": metadata,
    }
    report_path = args.report_dir / "capec_transformer_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved transformer model: {args.output_dir}")
    print(f"saved report: {report_path}")


def predict(args: argparse.Namespace) -> None:
    AutoModelForSequenceClassification, AutoTokenizer = import_transformers()

    metadata = json.loads((args.model_dir / "capec_transformer_metadata.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()

    if args.request:
        raw_request = args.request
    elif args.file:
        raw_request = Path(args.file).read_text(encoding="latin-1", errors="ignore")
    else:
        raise SystemExit("Use --request or --file.")

    text = extract_url_and_payload(raw_request) if metadata.get("url_payload_only", True) else raw_request
    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=int(metadata["max_length"]),
        return_tensors="pt",
    )
    with torch.no_grad():
        probabilities = torch.sigmoid(model(**encoded).logits).squeeze(0).numpy()

    threshold = args.threshold if args.threshold is not None else float(metadata["threshold"])
    ranked = sorted(zip(LABEL_COLUMNS, probabilities), key=lambda item: float(item[1]), reverse=True)
    predicted = [(label, float(probability)) for label, probability in ranked if float(probability) >= threshold]

    print("predicted_labels:")
    if predicted:
        for label, probability in predicted:
            print(f"- {label}: {probability:.4f}")
    else:
        print("- none above threshold")
    print("top_scores:")
    for label, probability in ranked[: args.top_k]:
        print(f"- {label}: {float(probability):.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train/predict CAPEC multi-label with BERT-style models.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    train_parser.add_argument("--output-dir", type=Path, default=Path("models/capec_transformer"))
    train_parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    train_parser.add_argument("--download", action="store_true")
    train_parser.add_argument("--limit", type=int, default=20000, help="0 means use all rows.")
    train_parser.add_argument("--attack-only", action="store_true")
    train_parser.add_argument("--model-name", default="distilbert-base-uncased")
    train_parser.add_argument("--max-length", type=int, default=192)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--lr", type=float, default=2e-5)
    train_parser.add_argument("--threshold", type=float, default=0.5)
    train_parser.add_argument("--url-payload-only", action=argparse.BooleanOptionalAction, default=True)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.set_defaults(func=train)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--model-dir", type=Path, default=Path("models/capec_transformer"))
    predict_parser.add_argument("--request")
    predict_parser.add_argument("--file")
    predict_parser.add_argument("--threshold", type=float, default=None)
    predict_parser.add_argument("--top-k", type=int, default=5)
    predict_parser.set_defaults(func=predict)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
