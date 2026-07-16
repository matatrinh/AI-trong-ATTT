from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from urllib.request import Request, urlopen


# ID file trên Harvard Dataverse. Dataset này là SR-BH 2020 multi-label,
# được gán nhãn theo CAPEC attack patterns.
SRBH_FILE_ID = 6319496
SRBH_URL = f"https://dataverse.harvard.edu/api/access/datafile/{SRBH_FILE_ID}"
SRBH_FILENAME = "data_capec_multilabel.csv"

# Dùng để phát hiện file tải dở. Nếu file nhỏ hơn số byte này thì không đọc,
# vì đọc file CSV bị cắt giữa chừng sẽ làm sai dữ liệu huấn luyện.
SRBH_FILESIZE = 436_437_661

# Các cột này mô tả request HTTP trong CSV. Ta không đưa nguyên dòng CSV vào
# model, mà ghép các cột quan trọng thành một HTTP request dạng text.
TEXT_COLUMNS = [
    "request_http_method",
    "request_http_request",
    "request_http_protocol",
    "request_user_agent",
    "request_referer",
    "request_host",
    "request_origin",
    "request_cookie",
    "request_content_type",
    "request_accept",
    "request_accept_language",
    "request_accept_encoding",
    "request_do_not_track",
    "request_connection",
    "request_body",
]

# Đây là vector nhãn multi-label. Mỗi cột là một nhãn 0/1 độc lập.
# Một request có thể có nhiều nhãn tấn công cùng lúc, ví dụ vừa SQL Injection
# vừa Input Data Manipulation, nên đây không phải bài toán single-class.
LABEL_COLUMNS = [
    "000 - Normal",
    "272 - Protocol Manipulation",
    "242 - Code Injection",
    "88 - OS Command Injection",
    "126 - Path Traversal",
    "66 - SQL Injection",
    "16 - Dictionary-based Password Attack",
    "310 - Scanning for Vulnerable Software",
    "153 - Input Data Manipulation",
    "248 - Command Injection",
    "274 - HTTP Verb Tampering",
    "194 - Fake the Source of Data",
    "34 - HTTP Response Splitting",
    "33 - HTTP Request Smuggling",
]


def download_srbh(raw_dir: Path) -> Path:
    """Tải dataset CAPEC/SR-BH và hỗ trợ resume nếu mạng bị ngắt."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / SRBH_FILENAME
    part_path = path.with_suffix(path.suffix + ".part")

    # Nếu file cuối đã đủ dung lượng thì dùng luôn, không tải lại.
    if path.exists() and path.stat().st_size >= SRBH_FILESIZE:
        print(f"exists: {path}")
        return path

    # Nếu file cuối tồn tại nhưng thiếu dung lượng, coi như tải dở và đổi
    # sang .part để lần sau tiếp tục tải.
    if path.exists() and path.stat().st_size < SRBH_FILESIZE:
        path.replace(part_path)

    downloaded = part_path.stat().st_size if part_path.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if downloaded:
        # HTTP Range yêu cầu server gửi tiếp từ byte đã tải, tránh tải lại
        # toàn bộ file 416 MB.
        headers["Range"] = f"bytes={downloaded}-"

    print(f"downloading SR-BH 2020 CAPEC dataset: {SRBH_URL}")
    request = Request(SRBH_URL, headers=headers)
    with urlopen(request) as response:
        # Nếu server không hỗ trợ resume thì xóa file .part và tải lại từ đầu.
        if downloaded and response.status != 206:
            downloaded = 0
            part_path.unlink(missing_ok=True)
        mode = "ab" if downloaded else "wb"
        output = part_path.open(mode)
        while True:
            # Đọc từng chunk 1 MB để không phải giữ cả file trong RAM.
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
        output.close()

    # Sau khi tải xong, bắt buộc kiểm tra đủ dung lượng. Nếu chưa đủ thì báo
    # lỗi để người dùng chạy lại lệnh download và resume.
    if part_path.stat().st_size < SRBH_FILESIZE:
        raise RuntimeError(
            f"Download incomplete: {part_path.stat().st_size}/{SRBH_FILESIZE} bytes. "
            "Run the download command again to resume."
        )
    part_path.replace(path)
    print(f"saved: {path}")
    return path


def row_to_request(row: dict[str, str]) -> str:
    """Ghép một dòng CSV thành request HTTP text để đưa vào pipeline NLP/CNN."""
    # Ba thành phần đầu tạo thành request line, ví dụ:
    # GET /wp-login.php HTTP/1.1
    method = row.get("request_http_method", "") or "GET"
    target = row.get("request_http_request", "") or "/"
    protocol = row.get("request_http_protocol", "") or "HTTP/1.1"
    lines = [f"{method} {target} {protocol}"]

    # Chỉ lấy các header có ý nghĩa cho web attack. Header rỗng bị bỏ qua để
    # request text gọn hơn.
    header_pairs = [
        ("Host", "request_host"),
        ("User-Agent", "request_user_agent"),
        ("Referer", "request_referer"),
        ("Origin", "request_origin"),
        ("Cookie", "request_cookie"),
        ("Content-Type", "request_content_type"),
        ("Accept", "request_accept"),
        ("Accept-Language", "request_accept_language"),
        ("Accept-Encoding", "request_accept_encoding"),
        ("DNT", "request_do_not_track"),
        ("Connection", "request_connection"),
    ]
    for header, column in header_pairs:
        value = row.get(column, "")
        if value:
            lines.append(f"{header}: {value}")

    body = row.get("request_body", "")
    if body:
        # HTTP body được tách khỏi header bằng một dòng trống, giống format
        # HTTP request thật.
        lines.extend(["", body])
    return "\n".join(lines)


def row_to_labels(row: dict[str, str]) -> list[int]:
    """Chuyển các cột CAPEC 0/1 trong CSV thành vector nhãn multi-label."""
    return [1 if str(row.get(column, "0")).strip() == "1" else 0 for column in LABEL_COLUMNS]


def load_srbh_requests(
    csv_path: Path,
    limit: int = 20000,
    seed: int = 42,
    attack_only: bool = False,
) -> tuple[list[str], list[list[int]]]:
    """Đọc dataset thành hai list: request text và vector nhãn CAPEC."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}. Run: python -m web_attack_cnn_demo.srbh_dataset --download")
    if csv_path.stat().st_size < SRBH_FILESIZE:
        raise RuntimeError(
            f"{csv_path} is incomplete: {csv_path.stat().st_size}/{SRBH_FILESIZE} bytes. "
            "Run: python -m web_attack_cnn_demo.srbh_dataset --download"
        )

    requests: list[str] = []
    labels: list[list[int]] = []

    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            y = row_to_labels(row)
            # y[0] là nhãn "000 - Normal". Nếu chỉ muốn học các loại attack,
            # bật --attack-only để loại bỏ traffic bình thường.
            if attack_only and y[0] == 1:
                continue
            requests.append(row_to_request(row))
            labels.append(y)
            # limit=0 nghĩa là không giới hạn, dùng toàn bộ dataset.
            if limit and limit > 0 and len(requests) >= limit:
                break

    # Shuffle để dữ liệu train/test không bị phụ thuộc thứ tự trong file CSV.
    rng = random.Random(seed)
    combined = list(zip(requests, labels))
    rng.shuffle(combined)
    return [item[0] for item in combined], [item[1] for item in combined]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/load SR-BH 2020 CAPEC multi-label dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    path = args.raw_dir / SRBH_FILENAME
    if args.download:
        path = download_srbh(args.raw_dir)
    requests, labels = load_srbh_requests(path, limit=args.limit)
    print(f"loaded sample: {len(requests)} requests")
    print(f"labels: {LABEL_COLUMNS}")
    print(f"first label vector: {labels[0] if labels else None}")


if __name__ == "__main__":
    main()
