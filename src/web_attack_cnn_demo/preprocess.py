from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import parse_qsl, unquote_plus, urlsplit

import numpy as np


# Regex bắt dòng đầu của HTTP request, ví dụ:
# GET /index.php?id=1 HTTP/1.1
REQUEST_LINE_RE = re.compile(r"^(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+(\S+)", re.I)

# Regex tách các token đáng chú ý trong payload/URL: từ, số, ký tự đặc biệt
# hay xuất hiện trong SQLi/XSS/path traversal như ', ", <, >, ;, =, +, -.
TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*|[0-9]+|%[0-9a-fA-F]{2}|[<>/\\'\";()=+-]")


def split_raw_requests(text: str) -> list[str]:
    """Split CSIC raw traffic into individual HTTP requests."""
    normalized = text.replace("\r\n", "\n")
    starts = [m.start() for m in re.finditer(r"(?m)^(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+", normalized)]
    requests: list[str] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(normalized)
        chunk = normalized[start:end].strip()
        if chunk:
            requests.append(chunk)
    return requests


def extract_url_and_payload(raw_request: str) -> str:
    """Keep the URL and body payload, dropping repetitive HTTP headers."""
    lines = raw_request.replace("\r\n", "\n").split("\n")
    if not lines:
        return ""

    first = lines[0].strip()
    match = REQUEST_LINE_RE.match(first)
    if not match:
        return raw_request.strip()

    # Giữ method + URL + body vì đây là nơi attacker thường can thiệp.
    # Header lặp lại nhiều nên không phải đặc trưng chính trong demo này.
    method, target = match.group(1).upper(), match.group(2)
    body = ""
    if "" in lines:
        blank_index = lines.index("")
        body = "\n".join(lines[blank_index + 1 :]).strip()
    return f"{method} {target} {body}".strip()


def _normalize_value(value: str) -> str:
    # Giải mã URL encoding: 1%20OR%201=1 -> 1 or 1=1, sau đó lowercase
    # để "UNION" và "union" được coi như cùng một token.
    value = unquote_plus(value).lower()
    # Gom các số thuần thành <num> để model không học thuộc từng ID cụ thể.
    if value.isdigit():
        return "<num>"
    # Cắt value quá dài để tránh token cực dài làm vocab nhiễu.
    if len(value) > 40:
        return value[:40]
    return value


def tokenize_request(raw_request: str) -> list[str]:
    """Tokenize URL and payload into path, parameter, and suspicious character tokens."""
    selected = extract_url_and_payload(raw_request)
    if not selected:
        return []

    parts = selected.split(maxsplit=2)
    method = parts[0].lower() if parts else "unknown"
    target = parts[1] if len(parts) > 1 else ""
    body = parts[2] if len(parts) > 2 else ""
    parsed = urlsplit(target)

    tokens = [f"method:{method}"]

    # Tách path thành từng đoạn. Ví dụ /blog/wp-login.php sẽ tạo token path:blog
    # và path:wp-login.php.
    for segment in parsed.path.split("/"):
        segment = unquote_plus(segment).strip().lower()
        if segment:
            tokens.append(f"path:{segment}")

    # Query string và body đều có dạng key=value&key2=value2 nên xử lý giống nhau.
    for source_name, query in (("query", parsed.query), ("body", body)):
        for key, value in parse_qsl(query, keep_blank_values=True, errors="ignore"):
            key_norm = unquote_plus(key).lower()
            value_norm = _normalize_value(value)
            if key_norm:
                # Lưu cả tên tham số và cặp key=value vì cả hai đều có thể mang
                # dấu hiệu tấn công.
                tokens.append(f"{source_name}_key:{key_norm}")
                tokens.append(f"{source_name}_pair:{key_norm}={value_norm}")
            # Thêm token lexical trong value để bắt các ký tự/keyword đáng ngờ.
            tokens.extend(f"lex:{tok.lower()}" for tok in TOKEN_RE.findall(value_norm))

    decoded = unquote_plus(selected).lower()
    # Marker thủ công giúp model dễ nhận các mẫu tấn công phổ biến, ví dụ
    # SQLi: select/union/or, XSS: script/<>, path traversal: ../.
    for marker in ("select", "union", "script", "../", " or ", " and ", "<", ">", "'", "\"", "--", "%00"):
        if marker in decoded:
            tokens.append(f"marker:{marker.strip() or marker}")

    return tokens


@dataclass
class BowImageVectorizer:
    # vocab_size là số token phổ biến nhất được giữ lại. Các token ngoài vocab
    # sẽ bị bỏ qua khi transform.
    vocab_size: int = 4096
    # image_width dùng để reshape vector Bag-of-Words thành ma trận 2D cho CNN.
    image_width: int = 64
    token_to_index: dict[str, int] | None = None

    def fit(self, requests: Iterable[str]) -> "BowImageVectorizer":
        counter: Counter[str] = Counter()
        for request in requests:
            # set(...) nghĩa là chỉ quan tâm token có xuất hiện hay không trong
            # request, không đếm lặp nhiều lần trong cùng một request.
            counter.update(set(tokenize_request(request)))
        most_common = counter.most_common(self.vocab_size)
        self.token_to_index = {token: idx for idx, (token, _) in enumerate(most_common)}
        return self

    @property
    def image_shape(self) -> tuple[int, int]:
        height = math.ceil(self.vocab_size / self.image_width)
        return height, self.image_width

    def transform_one(self, request: str) -> np.ndarray:
        if self.token_to_index is None:
            raise ValueError("Vectorizer has not been fitted.")

        height, width = self.image_shape
        # Vector nhị phân: token xuất hiện thì vị trí tương ứng = 1, ngược lại = 0.
        vector = np.zeros(height * width, dtype=np.float32)
        for token in tokenize_request(request):
            index = self.token_to_index.get(token)
            if index is not None:
                vector[index] = 1.0
        # CNN cần input dạng (channel, height, width). Channel=1 giống ảnh xám.
        return vector.reshape(1, height, width)

    def transform(self, requests: Iterable[str]) -> np.ndarray:
        return np.stack([self.transform_one(request) for request in requests])
