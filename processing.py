
%%writefile /content/drive/MyDrive/ESG_Streamlit/processing.py

import re
import unicodedata

import fitz
import pandas as pd
import pytesseract

from PIL import Image
from collections import Counter
import math
from underthesea import word_tokenize

# ============================================================
# 1. CLEAN TEXT
# ============================================================

def clean_line(s):

    if pd.isna(s):
        return ""

    s = unicodedata.normalize("NFC", str(s))

    s = (
        s.replace("\u00a0", " ")
         .replace("\u200b", "")
         .replace("\xad", "")
         .replace("\ufeff", "")
    )

    s = re.sub(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F]",
        " ",
        s
    )

    return re.sub(r"[ \t]+", " ", s).strip()

def normalize_page_line(line):
    """
    Chuẩn hóa dòng để nhận diện header/footer lặp lại.
    Ví dụ:
    Báo cáo Phát triển bền vững 2024 1.
    Báo cáo Phát triển bền vững 2024 2.
    -> báo cáo phát triển bền vững 2024
    """
    line = unicodedata.normalize("NFC", str(line))
    line = line.casefold().strip()

    # Loại số trang ở cuối dòng
    line = re.sub(
        r"[\s\-|]+\d{1,4}\s*[.!:;,]*$",
        "",
        line
    )

    line = re.sub(r"[.!:;,]+$", "", line)
    line = re.sub(r"\s+", " ", line).strip()

    return line


def remove_repeated_page_headers(pages_df):
    """
    Loại các dòng header/footer xuất hiện lặp lại
    trên nhiều trang của cùng một báo cáo.
    """

    if pages_df.empty:
        return pages_df

    pages_df = pages_df.copy()

    page_lines = []
    line_page_count = Counter()

    # Bước 1: Thu thập các dòng theo từng trang
    for _, row in pages_df.iterrows():

        lines = get_lines(row["text"])
        page_lines.append(lines)

        # Chỉ xét các dòng ngắn, thường là header/footer
        normalized_lines = {
            normalize_page_line(line)
            for line in lines
            if len(line) <= 120
        }

        normalized_lines.discard("")

        # Đếm số trang xuất hiện, không đếm số lần trong cùng trang
        line_page_count.update(normalized_lines)

    # Bước 2: Xác định ngưỡng xuất hiện lặp lại
    total_pages = len(pages_df)

    repeat_threshold = max(
        3,
        math.ceil(total_pages * 0.2)
    )

    repeated_lines = {
        line
        for line, count in line_page_count.items()
        if count >= repeat_threshold
    }

    # Bước 3: Loại các dòng lặp khỏi từng trang
    cleaned_texts = []

    for lines in page_lines:

        remaining_lines = []

        for line in lines:

            normalized = normalize_page_line(line)

            if normalized in repeated_lines:
                continue

            remaining_lines.append(line)

        cleaned_texts.append("\n".join(remaining_lines))

    pages_df["text"] = cleaned_texts

    print("\n========== HEADER/FOOTER CLEANING ==========")
    print("Tổng số trang:", total_pages)
    print("Số dòng lặp được nhận diện:", len(repeated_lines))
    print("Ngưỡng xuất hiện:", repeat_threshold, "trang")
    print("============================================\n")

    return pages_df

def get_lines(text):

    if pd.isna(text):
        return []

    lines = [
        clean_line(x)
        for x in str(text).splitlines()
    ]

    return [
        x for x in lines if x
    ]


# ============================================================
# 2. METRIC AND INFOGRAPHIC DETECTION
# ============================================================

METRIC_RE = re.compile(
    r"\d+(?:[.,]\d+)*\s*"
    r"(?:%|tấn|triệu đồng|nghìn giờ|giờ|đồng|"
    r"kg|kg CO₂|tấn CO₂|trên thang điểm 10)",
    flags=re.I
)

BULLET_RE = re.compile(
    r"^[•●▪◦‣⁃]\s*"
)


def looks_like_metric_line(line):

    return bool(METRIC_RE.search(line))


def looks_like_infographic(lines):

    metric_count = sum(
        looks_like_metric_line(line)
        for line in lines
    )

    short_numeric_lines = sum(
        len(line) <= 70
        and looks_like_metric_line(line)
        for line in lines
    )

    return (
        metric_count >= 3
        or short_numeric_lines >= 3
    )


# ============================================================
# 3. SENTENCE SPLITTING
# ============================================================


def split_sentences(text):

    text = re.sub(
        r"\s+",
        " ",
        str(text)
    ).strip()

    if not text:
        return []

    # ------------------------------------------------
    # 1. NHẬN DIỆN SỐ THỨ TỰ TIÊU ĐỀ
    # Ví dụ: 1. Tiêu đề, 2. Tiêu đề, 1.1. Tiêu đề
    # Tách số thứ tự khỏi câu đứng trước nó.
    # ------------------------------------------------

    text = re.sub(
        r'(?<!\d)\s+(\d+(?:\.\d+)*\.)\s+(?=[A-ZÀ-ỸĐ])',
        r' \n\1 ',
        text
    )

    # ------------------------------------------------
    # 2. TÁCH CÂU THEO LOGIC CŨ
    # ------------------------------------------------

    parts = re.split(
        r'(?<=[.!?])\s+(?=[A-ZÀ-ỸĐ0-9“"(\[])',
        text
    )

    return [
        p.strip(" \t\r\n•●▪◦‣⁃-")
        for p in parts
        if p.strip(" \t\r\n•●▪◦‣⁃-")
    ]



def split_bullet_items(lines):

    items = []
    current = []

    for line in lines:

        if BULLET_RE.match(line):

            if current:

                items.extend(
                    split_sentences(
                        " ".join(current)
                    )
                )

                current = []

            content = BULLET_RE.sub(
                "",
                line
            ).strip()

            if content:
                current.append(content)

        else:

            current.append(line)

    if current:

        items.extend(
            split_sentences(
                " ".join(current)
            )
        )

    return items


def split_text_block(text):

    lines = get_lines(text)

    if not lines:

        return (
            [],
            "empty",
            "Không có văn bản"
        )

    has_bullet = any(
        BULLET_RE.match(line)
        for line in lines
    )

    infographic = looks_like_infographic(lines)

    if has_bullet:

        units = split_bullet_items(lines)

        method = "bullet_and_sentence"

        note = (
            "Có số liệu/infographic; cần kiểm tra ngữ cảnh"
            if infographic else ""
        )

    elif infographic:

        units = []

        for line in lines:

            units.extend(
                split_sentences(line)
            )

        method = "line_preserving_infographic"

        note = (
            "Có nhiều dòng số liệu; "
            "cần kiểm tra bố cục PDF"
        )

    else:

        joined = " ".join(lines)

        units = split_sentences(joined)

        method = "paragraph_sentence"

        note = ""

    units = [
        unit for unit in units
        if unit.strip()
    ]

    return units, method, note


# ============================================================
# 3.1. SENTENCE CLEANING
# ============================================================

MIN_SENTENCE_LENGTH = 15
MIN_WORD_COUNT = 3


def clean_sentence(sentence):

    if pd.isna(sentence):
        return ""

    sentence = unicodedata.normalize(
        "NFC",
        str(sentence)
    )

    # Xóa ký tự điều khiển
    sentence = re.sub(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F]",
        " ",
        sentence
    )

    # Xóa ký tự zero-width
    sentence = re.sub(
        r"[\u200b-\u200f\ufeff]",
        "",
        sentence
    )

    # Chuẩn hóa khoảng trắng
    sentence = re.sub(
        r"\s+",
        " ",
        sentence
    )

    # Xóa dấu đầu dòng
    sentence = sentence.strip(
        " \t\r\n•●▪◦‣⁃-–—"
    )

    # Chuẩn hóa dấu câu lặp
    sentence = re.sub(
        r"[.]{2,}",
        ".",
        sentence
    )

    return sentence.strip()


# ============================================================
# 3.2. HEADING DETECTION
# ============================================================

HEADING_NAMES = [
    "giới thiệu",
    "tổng quan",
    "kết luận",
    "mục lục",
    "mục tiêu",
    "tầm nhìn",
    "sứ mệnh",
    "định hướng phát triển",
    "lời mở đầu",
    "thư ngỏ",
    "thông điệp chủ tịch",
    "thông điệp tổng giám đốc",
    "danh mục từ viết tắt",
    "phụ lục",
    "cam kết phát triển bền vững",
    "quản trị doanh nghiệp"
]


def is_heading(sentence):

    if not sentence:
        return False

    text = sentence.lower().strip()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    # Bỏ dấu câu ở cuối
    text = re.sub(
        r"[.:;,\-–—]+$",
        "",
        text
    ).strip()

    # Bỏ số thứ tự đầu dòng
    text_without_number = re.sub(
        r"^\d+(?:\.\d+)*\.?\s*",
        "",
        text
    ).strip()

    # Nhận diện CHƯƠNG 1, CHƯƠNG 2...
    if re.match(
        r"^chương\s+\d+",
        text,
        flags=re.IGNORECASE
    ):
        return True

    # Nhận diện tiêu đề
    for heading in HEADING_NAMES:

        pattern = (
            r"^"
            + re.escape(heading)
            + r"(?:\s+\d+)?$"
        )

        if re.match(
            pattern,
            text_without_number,
            flags=re.IGNORECASE
        ):
            return True

    return False


# ============================================================
# 3.2.1. APPENDIX DETECTION
# ============================================================

def is_appendix_sentence(sentence):

    if not sentence:
        return False

    # Loại mọi câu có chứa cụm từ "phụ lục"
    # Không phân biệt chữ hoa/thường
    # Chấp nhận khoảng trắng giữa hai từ

    return bool(
        re.search(
            r"phụ\s*lục",
            str(sentence),
            flags=re.IGNORECASE
        )
    )


# ============================================================
# 3.3. VALIDATE SENTENCE
# ============================================================

SHORT_SENTENCE_ALLOWLIST = [
    r"không phát sinh",
    r"không đầu tư",
    r"không tài trợ",
    r"không sử dụng",
    r"không áp dụng",
    r"không có",
    r"chưa phát sinh",
    r"đã hoàn thành",
    r"bảo vệ môi trường",
    r"bình đẳng giới",
    r"quyền con người",
    r"tín dụng xanh"
]


def is_valid_sentence(sentence):

    if not sentence:
        return False

    # 1. Loại tiêu đề
    if is_heading(sentence):
        return False

    # 2. Loại câu chỉ chứa số hoặc ký hiệu
    if not re.search(
        r"[A-Za-zÀ-ỹĐđ]",
        sentence
    ):
        return False

    sentence_lower = sentence.lower()

    # 3. Giữ lại một số câu ngắn có ý nghĩa
    for pattern in SHORT_SENTENCE_ALLOWLIST:

        if re.search(
            pattern,
            sentence_lower
        ):
            return True

    # 4. Loại câu quá ngắn
    if len(sentence) < MIN_SENTENCE_LENGTH:
        return False

    # 5. Kiểm tra số lượng từ
    words = sentence.split()

    if len(words) < MIN_WORD_COUNT:
        return False

    return True


# ============================================================
# 4. PDF EXTRACTION
# ============================================================

def extract_pdf_pages(pdf_bytes, pdf_type):

    records = []

    if not pdf_bytes:
        raise ValueError("File PDF không có dữ liệu.")

    with fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as doc:

        total_pages = len(doc)

        if total_pages == 0:
            raise ValueError("PDF không có trang.")

        for page_index, page in enumerate(doc):

            page_number = page_index + 1

            if pdf_type == "PDF điện tử":

                text = page.get_text("text")

                method = "PDF text"

            elif pdf_type == "PDF scan":

                pix = page.get_pixmap(
                    matrix=fitz.Matrix(2, 2),
                    alpha=False
                )

                image = Image.frombytes(
                    "RGB",
                    [pix.width, pix.height],
                    pix.samples
                )

                text = pytesseract.image_to_string(
                    image,
                    lang="vie+eng"
                )

                method = "OCR vie+eng"

            else:

                raise ValueError(
                    "Định dạng PDF không hợp lệ."
                )

            text = (
                clean_line(text)
                if not text
                else unicodedata.normalize("NFC", text)
            )

            records.append({

                "page": page_number,
                "text": text,
                "text_length": len(text),
                "extraction_method": method

            })

    return pd.DataFrame(records)


# ============================================================
# 5. BUILD SENTENCE DATAFRAME
# ============================================================

def build_sentence_dataframe(
    pages_df,
    company,
    file_name,
    report_type
):
    pages_df = remove_repeated_page_headers(pages_df)

    records = []

    total_extracted = 0
    total_removed = 0

    removed_appendix = 0
    removed_headings = 0
    removed_short = 0
    removed_invalid = 0

    for _, row in pages_df.iterrows():

        page_number = int(row["page"])

        text = row["text"]

        units, split_method, review_note = (
            split_text_block(text)
        )

        sentence_index = 0

        for sentence in units:

            total_extracted += 1

            # 1. Làm sạch câu
            sentence = clean_sentence(sentence)

            # 2. Loại câu chứa "phụ lục"
            if is_appendix_sentence(sentence):

                total_removed += 1
                removed_appendix += 1
                continue

            # 3. Loại tiêu đề
            if is_heading(sentence):

                total_removed += 1
                removed_headings += 1
                continue

            # 4. Loại câu không hợp lệ
            if not is_valid_sentence(sentence):

                total_removed += 1

                if len(sentence) < MIN_SENTENCE_LENGTH:
                    removed_short += 1
                else:
                    removed_invalid += 1

                continue

            sentence_index += 1

            # 5. Lưu câu hợp lệ
            records.append({

                "company": company,

                "file_name": file_name,

                "page": page_number,

                "sentence_id": (
                    f"{company}_{page_number}_"
                    f"{sentence_index:03d}"
                ),

                "sentence": sentence,

                "split_method": split_method,

                "review_note": review_note,

                "report_type": report_type

            })

    columns = [
        "company",
        "file_name",
        "page",
        "sentence_id",
        "sentence",
        "split_method",
        "review_note",
        "report_type"
    ]

    result_df = pd.DataFrame(
        records,
        columns=columns
    )

    # ========================================================
    # 6. PROCESSING SUMMARY
    # ========================================================

    print("\n========== SENTENCE PROCESSING ==========")

    print("Tổng câu sau tách:", total_extracted)

    print("Số câu thuộc phụ lục bị loại:", removed_appendix)

    print("Số tiêu đề bị loại:", removed_headings)

    print("Số câu ngắn bị loại:", removed_short)

    print("Số câu không hợp lệ:", removed_invalid)

    print("Tổng số câu bị loại:", total_removed)

    print("Số câu hợp lệ:", len(result_df))

    if total_extracted > 0:

        print(
            "Tỷ lệ giữ lại:",
            round(
                len(result_df) / total_extracted * 100,
                2
            ),
            "%"
        )

    print("=========================================\n")

    return result_df
