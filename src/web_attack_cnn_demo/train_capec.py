from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .model import HttpCnn
from .preprocess import BowImageVectorizer
from .srbh_dataset import LABEL_COLUMNS, SRBH_FILENAME, download_srbh, load_srbh_requests


class HttpRequestDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Vectorize request theo từng batch để tránh lưu toàn bộ ma trận ảnh trong RAM."""

    def __init__(
        self,
        requests: list[str],
        labels: np.ndarray,
        vectorizer: BowImageVectorizer,
    ) -> None:
        self.requests = requests
        self.labels = labels
        self.vectorizer = vectorizer

    def __len__(self) -> int:
        # DataLoader gọi hàm này để biết dataset có bao nhiêu mẫu.
        return len(self.requests)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Mỗi khi DataLoader cần một mẫu, ta mới biến request text thành ảnh
        # Bag-of-Words. Cách này tiết kiệm RAM hơn transform toàn bộ dataset.
        features = torch.from_numpy(self.vectorizer.transform_one(self.requests[index]))
        target = torch.from_numpy(self.labels[index])
        return features, target


def compute_multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | dict[str, float]]:
    """Tính metric cho bài toán multi-label CAPEC."""
    # F1 riêng từng nhãn giúp biết nhãn nào model học tốt/kém.
    per_label_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    return {
        # Exact match rất nghiêm: một request chỉ đúng nếu cả 14 nhãn đều đúng.
        "exact_match_accuracy": float(np.mean(np.all(y_true == y_pred, axis=1))),
        # Hamming loss là tỷ lệ nhãn sai trên tổng số nhãn, hợp với multi-label.
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        # Micro-* gộp toàn bộ nhãn lại trước khi tính, hữu ích khi dữ liệu lệch lớp.
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        # Macro-F1 tính F1 từng nhãn rồi lấy trung bình, nhãn hiếm có trọng số ngang
        # nhãn phổ biến.
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_label_f1": {label: float(score) for label, score in zip(LABEL_COLUMNS, per_label_f1)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-label CNN on SR-BH 2020 CAPEC dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--download", action="store_true")
    # limit=0 nghĩa là dùng toàn bộ dataset. Khi chạy Colab/Mac RAM thấp nên để
    # limit 10000/20000 trước để demo.
    parser.add_argument("--limit", type=int, default=0, help="0 means use all rows.")
    parser.add_argument("--attack-only", action="store_true", help="Drop rows labeled as Normal.")
    # vocab-size càng lớn càng giữ nhiều token, có thể tốt hơn nhưng tốn RAM hơn.
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--image-width", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--gpu-memory-fraction",
        type=float,
        default=None,
        help="Optional fraction of total CUDA memory reserved for this process (for example 0.83 for about 10 GB on a 12 GB GPU).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.gpu_memory_fraction is not None and not 0 < args.gpu_memory_fraction <= 1:
        parser.error("--gpu-memory-fraction must be greater than 0 and at most 1.")

    if args.download:
        download_srbh(args.raw_dir)

    csv_path = args.raw_dir / SRBH_FILENAME
    # requests: list chuỗi HTTP request; labels: list vector 14 chiều 0/1.
    requests, labels = load_srbh_requests(csv_path, limit=args.limit, seed=args.seed, attack_only=args.attack_only)
    y = np.asarray(labels, dtype=np.float32)

    # Chia 70% train, 30% test. random_state giúp kết quả lặp lại được.
    train_req, test_req, y_train, y_test = train_test_split(
        requests,
        y,
        test_size=0.30,
        random_state=args.seed,
    )

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Fit vectorizer chỉ trên tập train để tránh "nhìn trước" token của test set.
    vectorizer = BowImageVectorizer(vocab_size=args.vocab_size, image_width=args.image_width).fit(train_req)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        cuda_device_index = torch.cuda.current_device()
        if args.gpu_memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device=cuda_device_index)
        print(f"device: {torch.cuda.get_device_name(cuda_device_index)}")
        if args.gpu_memory_fraction is not None:
            print(f"CUDA memory limit: {args.gpu_memory_fraction:.2%} of total VRAM")
    else:
        print("device: CPU (CUDA is unavailable)")

    # pin_memory giúp copy batch từ CPU sang GPU nhanh hơn khi có CUDA.
    use_pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        HttpRequestDataset(train_req, y_train, vectorizer),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        HttpRequestDataset(test_req, y_test, vectorizer),
        batch_size=args.batch_size,
        pin_memory=use_pin_memory,
    )

    # output_dim=14 vì dataset có 14 cột nhãn CAPEC.
    model = HttpCnn(vectorizer.image_shape, output_dim=len(LABEL_COLUMNS)).to(device)

    # Multi-label: mỗi nhãn là một bài toán yes/no độc lập.
    # BCEWithLogitsLoss = sigmoid + binary cross entropy trong một hàm ổn định số.
    # Không dùng CrossEntropyLoss vì CrossEntropy giả định mỗi mẫu chỉ có 1 class.
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history: list[dict[str, float]] = []
    final_metrics: dict[str, float | dict[str, float]] = {}
    for epoch in range(1, args.epochs + 1):
        # TRAIN PHASE: bật dropout, tính gradient và cập nhật trọng số.
        model.train()
        losses: list[float] = []
        for features, targets in train_loader:
            features = features.to(device, non_blocking=use_pin_memory)
            targets = targets.to(device, non_blocking=use_pin_memory)
            # Xóa gradient cũ, nếu không PyTorch sẽ cộng dồn gradient qua batch.
            optimizer.zero_grad()
            loss = criterion(model(features), targets)
            # Backpropagation: tính gradient theo loss.
            loss.backward()
            # Adam cập nhật trọng số model.
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        # EVALUATION PHASE: tắt dropout và không tính gradient để tiết kiệm RAM.
        model.eval()
        true_batches: list[np.ndarray] = []
        prediction_batches: list[np.ndarray] = []
        with torch.no_grad():
            for features, targets in test_loader:
                # Model trả logits, sigmoid đổi logits thành xác suất 0..1 cho
                # từng nhãn CAPEC.
                probabilities = torch.sigmoid(model(features.to(device, non_blocking=use_pin_memory))).cpu().numpy()
                # Xác suất >= threshold thì coi nhãn đó xuất hiện.
                prediction_batches.append((probabilities >= args.threshold).astype(np.int64))
                true_batches.append(targets.numpy().astype(np.int64))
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

    # Checkpoint lưu đủ thông tin để predict lại: trọng số model, shape input,
    # số output, danh sách nhãn và threshold.
    checkpoint = {
        "model_state": model.state_dict(),
        "image_shape": vectorizer.image_shape,
        "output_dim": len(LABEL_COLUMNS),
        "labels": LABEL_COLUMNS,
        "threshold": args.threshold,
        "task": "srbh_capec_multilabel",
    }
    torch.save(checkpoint, args.model_dir / "capec_cnn.pt")
    # Vectorizer phải được lưu cùng model, vì khi predict cần đúng token_to_index
    # đã học từ tập train.
    joblib.dump(vectorizer, args.processed_dir / "capec_bow_vectorizer.joblib")

    # Report JSON dùng để đưa vào báo cáo: tham số train, metric cuối và lịch sử
    # metric theo epoch.
    report = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "labels": LABEL_COLUMNS,
        "final_metrics": final_metrics,
        "history": history,
    }
    (args.report_dir / "capec_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved model: {args.model_dir / 'capec_cnn.pt'}")
    print(f"saved vectorizer: {args.processed_dir / 'capec_bow_vectorizer.joblib'}")
    print(f"saved report: {args.report_dir / 'capec_metrics.json'}")


if __name__ == "__main__":
    main()
