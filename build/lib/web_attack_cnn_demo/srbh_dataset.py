from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from urllib.request import Request, urlopen


SRBH_FILE_ID = 6319496
SRBH_URL = f"https://dataverse.harvard.edu/api/access/datafile/{SRBH_FILE_ID}"
SRBH_FILENAME = "data_capec_multilabel.csv"
SRBH_FILESIZE = 436_437_661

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
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / SRBH_FILENAME
    part_path = path.with_suffix(path.suffix + ".part")

    if path.exists() and path.stat().st_size >= SRBH_FILESIZE:
        print(f"exists: {path}")
        return path
    if path.exists() and path.stat().st_size < SRBH_FILESIZE:
        path.replace(part_path)

    downloaded = part_path.stat().st_size if part_path.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if downloaded:
        headers["Range"] = f"bytes={downloaded}-"

    print(f"downloading SR-BH 2020 CAPEC dataset: {SRBH_URL}")
    request = Request(SRBH_URL, headers=headers)
    with urlopen(request) as response:
        if downloaded and response.status != 206:
            downloaded = 0
            part_path.unlink(missing_ok=True)
        mode = "ab" if downloaded else "wb"
        output = part_path.open(mode)
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
        output.close()

    if part_path.stat().st_size < SRBH_FILESIZE:
        raise RuntimeError(
            f"Download incomplete: {part_path.stat().st_size}/{SRBH_FILESIZE} bytes. "
            "Run the download command again to resume."
        )
    part_path.replace(path)
    print(f"saved: {path}")
    return path


def row_to_request(row: dict[str, str]) -> str:
    method = row.get("request_http_method", "") or "GET"
    target = row.get("request_http_request", "") or "/"
    protocol = row.get("request_http_protocol", "") or "HTTP/1.1"
    lines = [f"{method} {target} {protocol}"]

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
        lines.extend(["", body])
    return "\n".join(lines)


def row_to_labels(row: dict[str, str]) -> list[int]:
    return [1 if str(row.get(column, "0")).strip() == "1" else 0 for column in LABEL_COLUMNS]


def load_srbh_requests(
    csv_path: Path,
    limit: int = 20000,
    seed: int = 42,
    attack_only: bool = False,
) -> tuple[list[str], list[list[int]]]:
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
            if attack_only and y[0] == 1:
                continue
            requests.append(row_to_request(row))
            labels.append(y)
            if limit and limit > 0 and len(requests) >= limit:
                break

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
