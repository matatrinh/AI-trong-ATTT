from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "reports" / "capec_metrics.json"
CSV_PATH = ROOT / "data" / "raw" / "data_capec_multilabel.csv"
OUTPUT_PATH = ROOT / "Bao_cao_ket_qua_train_CAPEC.docx"
SKILL_TABLE_HELPERS = Path(
    r"C:\Users\phamk\.codex\plugins\cache\openai-primary-runtime\documents\26.709.11516\skills\documents\scripts"
)
sys.path.insert(0, str(SKILL_TABLE_HELPERS))
from table_geometry import apply_table_geometry  # noqa: E402


BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
INK = "0B2545"
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
MUTED = "666666"
RED = "9B1C1C"
GREEN = "1F3A5F"


def set_run_font(run, size: float, *, bold: bool = False, color: str = "000000", italic: bool = False) -> None:
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_text(cell, text: str, *, bold: bool = False, color: str = "000000", size: float = 9.5) -> None:
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(text)
    set_run_font(run, size, bold=bold, color=color)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def add_page_number(paragraph) -> None:
    paragraph.add_run("Trang ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for style_name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = doc.styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    header.paragraph_format.space_after = Pt(0)
    set_run_font(header.add_run("WEB ATTACK DETECTION | CAPEC CNN"), 8.5, bold=True, color=MUTED)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.paragraph_format.space_before = Pt(0)
    set_run_font(footer.add_run("Báo cáo kết quả thực nghiệm | "), 8.5, color=MUTED)
    add_page_number(footer)


def add_title_block(doc: Document) -> None:
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title.paragraph_format.space_before = Pt(12)
    title.paragraph_format.space_after = Pt(4)
    set_run_font(title.add_run("BÁO CÁO KẾT QUẢ HUẤN LUYỆN CAPEC"), 22, bold=True, color=INK)

    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(16)
    set_run_font(
        subtitle.add_run("Phát hiện và nhận diện đa nhãn các kiểu tấn công web bằng CNN"),
        12,
        color=MUTED,
    )

    for label, value in [
        ("Dataset", "SR-BH 2020 CAPEC multi-label (907.815 HTTP requests, 14 nhãn)"),
        ("Mục tiêu", "Phân loại Normal và các CAPEC attack pattern trên HTTP request"),
        ("Thiết lập", "Train/test 70/30, seed 42, train toàn bộ dữ liệu"),
        ("Ngày chạy", date.today().strftime("%d/%m/%Y")),
    ]:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(2)
        set_run_font(paragraph.add_run(f"{label}: "), 10.5, bold=True, color=INK)
        set_run_font(paragraph.add_run(value), 10.5, color="000000")


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[int]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.style = "Table Grid"
    for cell, text in zip(table.rows[0].cells, headers):
        set_cell_shading(cell, LIGHT_GRAY)
        set_cell_text(cell, text, bold=True, color=INK, size=9.5)
    for row in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            set_cell_text(cell, text)
    apply_table_geometry(table, widths, table_width_dxa=sum(widths), indent_dxa=120)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_note(doc: Document, label: str, body: str, color: str = GREEN) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.autofit = False
    cell = table.cell(0, 0)
    set_cell_shading(cell, LIGHT_BLUE)
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(f"{label}: ")
    set_run_font(run, 10.5, bold=True, color=color)
    run = paragraph.add_run(body)
    set_run_font(run, 10.5, color="000000")
    apply_table_geometry(table, [9360], table_width_dxa=9360, indent_dxa=120)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def label_counts(labels: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    with CSV_PATH.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        for row in csv.DictReader(handle):
            for label in labels:
                if str(row.get(label, "0")).strip() == "1":
                    counts[label] += 1
    return counts


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def add_paragraph(doc: Document, text: str, *, bold_start: str | None = None) -> None:
    paragraph = doc.add_paragraph()
    if bold_start and text.startswith(bold_start):
        set_run_font(paragraph.add_run(bold_start), 11, bold=True, color=INK)
        set_run_font(paragraph.add_run(text[len(bold_start) :]), 11)
    else:
        set_run_font(paragraph.add_run(text), 11)


def main() -> None:
    if not METRICS_PATH.exists() or not CSV_PATH.exists():
        raise FileNotFoundError("Missing CAPEC metrics or raw dataset. Train CAPEC first.")
    report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics = report["final_metrics"]
    history = report["history"]
    labels = report["labels"]
    args = report["args"]
    counts = label_counts(labels)

    doc = Document()
    configure_document(doc)
    add_title_block(doc)

    doc.add_heading("1. Tóm tắt kết quả", level=1)
    add_note(
        doc,
        "Kết quả chính",
        f"Micro-F1 đạt {percent(metrics['micro_f1'])}; exact-match accuracy đạt "
        f"{percent(metrics['exact_match_accuracy'])}. Model hoạt động tốt trên các nhãn phổ biến, "
        "nhưng hiệu năng giữa các loại tấn công chưa đồng đều.",
    )
    add_table(
        doc,
        ["Chỉ số", "Giá trị", "Diễn giải"],
        [
            ["Micro Precision", percent(metrics["micro_precision"]), "Độ chính xác khi gộp mọi nhãn."],
            ["Micro Recall", percent(metrics["micro_recall"]), "Tỷ lệ nhãn thật được phát hiện khi gộp mọi nhãn."],
            ["Micro-F1", percent(metrics["micro_f1"]), "Cân bằng Precision và Recall trên tổng tất cả nhãn."],
            ["Macro-F1", percent(metrics["macro_f1"]), "F1 trung bình đều theo từng nhãn CAPEC."],
            ["Exact-match accuracy", percent(metrics["exact_match_accuracy"]), "Một request chỉ đúng khi toàn bộ nhãn đều đúng."],
            ["Hamming loss", f"{metrics['hamming_loss']:.4f}", "Tỷ lệ nhãn dự đoán sai; càng thấp càng tốt."],
            ["Loss", f"{metrics['loss']:.4f}", "Sai số huấn luyện ở epoch cuối; dùng để tối ưu model."],
        ],
        [2100, 1500, 5760],
    )

    doc.add_heading("2. Bài toán và cấu hình thực nghiệm", level=1)
    add_paragraph(
        doc,
        "Bài toán: Nhận một HTTP request và dự đoán đồng thời 14 nhãn gồm Normal cùng các loại "
        "tấn công CAPEC, ví dụ SQL Injection, Path Traversal, Command Injection và HTTP Request Smuggling.",
        bold_start="Bài toán: ",
    )
    add_table(
        doc,
        ["Thành phần", "Thiết lập"],
        [
            ["Dataset", "SR-BH 2020 CAPEC multi-label; 907.815 request; 14 nhãn."],
            ["Tiền xử lý", "Token hóa request; Bag-of-Words nhị phân; vocabulary 8.192 token; reshape 128 x 64."],
            ["Mô hình", "CNN 2D ba lớp convolution; đầu ra 14 logit; sigmoid cho multi-label."],
            ["Loss / optimizer", "BCEWithLogitsLoss / Adam; learning rate 0,001."],
            ["Chia dữ liệu", "70% train, 30% test; seed 42."],
            ["Huấn luyện", f"{args['epochs']} epoch; batch size {args['batch_size']}; threshold {args['threshold']}."],
            ["Phần cứng", "NVIDIA GeForce RTX 3060 12 GB; giới hạn tiến trình PyTorch ở 80% VRAM."],
        ],
        [2700, 6660],
    )

    doc.add_heading("3. Giải thích các chỉ số", level=1)
    add_paragraph(doc, "Micro-F1: Gộp tất cả nhãn của mọi request rồi tính F1. Chỉ số này phản ánh hiệu năng tổng thể, nhưng các lớp có nhiều mẫu ảnh hưởng mạnh hơn.", bold_start="Micro-F1: ")
    add_paragraph(doc, "Macro-F1: Tính F1 riêng cho từng loại attack rồi lấy trung bình. Mỗi nhãn có trọng số ngang nhau, vì vậy phản ánh rõ hơn khả năng nhận diện các lớp hiếm.", bold_start="Macro-F1: ")
    add_paragraph(doc, "Exact-match accuracy: Một HTTP request chỉ được tính đúng khi model dự đoán chính xác toàn bộ vector 14 nhãn. Đây là tiêu chí nghiêm ngặt trong multi-label classification.", bold_start="Exact-match accuracy: ")
    add_paragraph(doc, "Loss: Sai số BCE được tối ưu trong quá trình train. Loss giảm từ epoch 1 đến epoch 10 cho thấy model đã hội tụ dần; không nên dùng loss một mình để kết luận chất lượng phân loại.", bold_start="Loss: ")

    doc.add_heading("4. Diễn biến huấn luyện", level=1)
    history_rows = [
        [
            str(index),
            f"{entry['loss']:.4f}",
            percent(entry["micro_f1"]),
            percent(entry["macro_f1"]),
            percent(entry["exact_match_accuracy"]),
        ]
        for index, entry in enumerate(history, start=1)
    ]
    add_table(doc, ["Epoch", "Loss", "Micro-F1", "Macro-F1", "Exact-match"], history_rows, [1200, 1500, 2100, 2100, 2460])
    add_note(
        doc,
        "Nhận xét",
        "Micro-F1 tăng từ 94,85% lên 95,51%. Từ epoch 7 đến 10 mức tăng rất nhỏ, do đó 10 epoch là thiết lập hợp lý cho lần chạy hiện tại.",
    )

    doc.add_heading("5. Kết quả theo từng nhãn CAPEC", level=1)
    label_rows = []
    for label in labels:
        score = metrics["per_label_f1"][label]
        label_rows.append([label, f"{counts[label]:,}", percent(score)])
    add_table(doc, ["Nhãn CAPEC", "Số request có nhãn", "F1 trên test"], label_rows, [5100, 2200, 2060])
    add_note(
        doc,
        "Lưu ý quan trọng",
        "Command Injection chỉ có 1 mẫu trong toàn bộ dataset nên F1 = 0% không đủ ý nghĩa thống kê. Input Data Manipulation có 2.272 mẫu nhưng F1 = 0%, cần kiểm tra kỹ phân bố train/test, nhãn chồng lấp và threshold riêng cho lớp này.",
        color=RED,
    )

    doc.add_heading("6. Kết luận và hướng cải tiến", level=1)
    add_paragraph(doc, "Kết luận: Model CNN đạt chất lượng tổng thể cao trên dataset CAPEC, thể hiện ở Micro-F1 95,51% và exact-match accuracy 94,56%. Tuy nhiên Macro-F1 74,80% cho thấy hiệu năng theo từng loại attack chưa đồng đều.", bold_start="Kết luận: ")
    add_paragraph(doc, "Hướng cải tiến 1: Báo cáo thêm support, Precision, Recall và F1 từng nhãn; không chỉ dùng Micro-F1.", bold_start="Hướng cải tiến 1: ")
    add_paragraph(doc, "Hướng cải tiến 2: Cân bằng dữ liệu hoặc dùng class weight/focal loss cho các lớp hiếm.", bold_start="Hướng cải tiến 2: ")
    add_paragraph(doc, "Hướng cải tiến 3: Điều chỉnh threshold theo từng nhãn thay vì cố định 0,5 cho tất cả nhãn.", bold_start="Hướng cải tiến 3: ")
    add_paragraph(doc, "Hướng cải tiến 4: So sánh CNN với baseline TF-IDF + Logistic Regression hoặc mô hình character-level CNN.", bold_start="Hướng cải tiến 4: ")

    doc.add_heading("Nguồn dữ liệu và tệp kết quả", level=2)
    add_paragraph(doc, "Dataset: SR-BH 2020 CAPEC multi-label dataset, DOI: 10.7910/DVN/OGOIXX.")
    add_paragraph(doc, "Kết quả gốc: reports/capec_metrics.json; model: models/capec_cnn.pt; vectorizer: data/processed/capec_bow_vectorizer.joblib.")

    doc.core_properties.title = "Báo cáo kết quả huấn luyện CAPEC CNN"
    doc.core_properties.subject = "Web attack detection using multi-label CAPEC classification"
    doc.core_properties.author = ""
    doc.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
