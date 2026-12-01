
%%writefile /content/drive/MyDrive/ESG_Streamlit/esg_scoring.py

import re
import numpy as np
import pandas as pd

# ==========================================
# 1. ESG TOPIC FRAMEWORK
# ==========================================

TOPICS = [
    "Thiên nhiên",
    "Biến đổi khí hậu",
    "Phát điện & năng lượng",
    "Không đầu tư vào vũ khí",
    "Bình đẳng giới",
    "Quyền con người",
    "Quyền lao động",
    "Tài chính toàn diện",
    "Bảo vệ người tiêu dùng",
    "Thuế",
    "Chống tham nhũng",
    "Minh bạch & trách nhiệm giải trình"
]

PILLAR_MAP = {
    "Thiên nhiên": "E",
    "Biến đổi khí hậu": "E",
    "Phát điện & năng lượng": "E",

    "Không đầu tư vào vũ khí": "S",
    "Bình đẳng giới": "S",
    "Quyền con người": "S",
    "Quyền lao động": "S",
    "Tài chính toàn diện": "S",

    "Bảo vệ người tiêu dùng": "G",
    "Thuế": "G",
    "Chống tham nhũng": "G",
    "Minh bạch & trách nhiệm giải trình": "G"
}

QUALITATIVE_PATTERNS = [
    r"chính sách", r"cam kết", r"triển khai",
    r"thực hiện", r"ban hành", r"chương trình",
    r"quy định", r"kiểm soát", r"đào tạo",
    r"hỗ trợ", r"quy trình", r"biện pháp",
    r"hoạt động"
]

RESULT_PATTERNS = [
    r"kết quả", r"đạt được", r"hoàn thành",
    r"mục tiêu", r"tiến độ", r"so với",
    r"giảm", r"tăng", r"tiết kiệm",
    r"trong năm", r"ghi nhận"
]

PERCENT_PATTERN = re.compile(
    r"(?<!\w)\d+(?:[.,]\d+)*\s*(?:%|phần trăm)",
    re.IGNORECASE
)

UNIT_NUMBER_PATTERN = re.compile(
    r"(?<!\w)\d+(?:[.,]\d+)*\s*"
    r"(?:tỷ đồng|triệu đồng|nghìn đồng|"
    r"người|nhân viên|khách hàng|tấn|kg|"
    r"kwh|mwh|gwh|ha|vụ|ngày|giờ|đồng|vnđ)\b",
    re.IGNORECASE
)


# ==========================================
# 2. SCORE EACH EVIDENCE SENTENCE
# ==========================================

def has_pattern(text, patterns):
    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


def has_numeric_evidence(text):
    return bool(
        PERCENT_PATTERN.search(text)
        or UNIT_NUMBER_PATTERN.search(text)
    )


def score_sentence(sentence):
    text = str(sentence).strip().lower()

    has_number = has_numeric_evidence(text)
    has_result = has_pattern(text, RESULT_PATTERNS)
    has_qualitative = has_pattern(text, QUALITATIVE_PATTERNS)

    if has_number and has_result:
        return 3, "Có số liệu và tín hiệu kết quả/mục tiêu"

    if has_number:
        return 2, "Có tín hiệu số liệu"

    if has_qualitative:
        return 1, "Có tín hiệu chính sách/hoạt động định tính"

    return 1, "Có câu được phân loại; cần kiểm tra nội dung"


# ==========================================
# 3. PREPARE CLASSIFIED SENTENCES
# ==========================================

def normalize_text(value):
    return re.sub(
        r"\s+",
        " ",
        str(value).strip().lower()
    )


def calculate_esg_scores(predicted_df):
    """
    Input:
        DataFrame sau khi chạy Model 1 và Model 2.

    Required columns:
        company, file_name, page, sentence,
        ESG_label, subtopic_label

    Output:
        summary_df: điểm tổng hợp theo báo cáo
        detail_df: điểm chi tiết theo 12 chủ đề
        evidence_df: câu bằng chứng đã chấm điểm
    """

    required = [
        "company", "file_name", "page",
        "sentence", "ESG_label", "subtopic_label"
    ]

    missing = [
        col for col in required
        if col not in predicted_df.columns
    ]

    if missing:
        raise ValueError(
            f"Thiếu cột đầu vào để chấm điểm: {missing}"
        )

    df = predicted_df.copy()

    # Chuẩn hóa dữ liệu
    for col in [
        "company", "file_name", "sentence",
        "ESG_label", "subtopic_label"
    ]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["ESG_label"] = df["ESG_label"].str.upper()

    # Chỉ sử dụng câu được Model 1 xác định thuộc E/S/G
    df = df[
        df["ESG_label"].isin(["E", "S", "G"])
        & df["sentence"].ne("")
    ].copy()

    # Chuẩn hóa tên sub-topic để đối chiếu
    topic_lookup = {
        normalize_text(topic): topic
        for topic in TOPICS
    }

    df["topic"] = df["subtopic_label"].map(
        lambda x: topic_lookup.get(normalize_text(x))
    )

    # Chỉ giữ câu thuộc framework 12 chủ đề
    evidence_df = df[
        df["topic"].notna()
    ].copy()

    # Loại câu trùng trong cùng báo cáo và chủ đề
    evidence_df = evidence_df.drop_duplicates(
        subset=[
            "company", "file_name",
            "topic", "sentence"
        ]
    )

    # Chấm điểm từng câu
    sentence_scores = evidence_df["sentence"].apply(
        score_sentence
    )

    evidence_df["sentence_score"] = sentence_scores.apply(
        lambda x: x[0]
    )

    evidence_df["sentence_reason"] = sentence_scores.apply(
        lambda x: x[1]
    )

    # Danh sách báo cáo
    reports = (
        predicted_df[
            ["company", "file_name"]
        ]
        .drop_duplicates()
        .copy()
    )

    reports = reports[
        reports["company"].notna()
        & reports["file_name"].notna()
    ]

    # Tổng hợp bằng chứng theo chủ đề
    if len(evidence_df) > 0:
        topic_evidence = (
            evidence_df.groupby(
                ["company", "file_name", "topic"],
                as_index=False
            )
            .agg(
                evidence_count=("sentence", "nunique"),
                score_0_3=("sentence_score", "max"),
                evidence_pages=(
                    "page",
                    lambda x: ", ".join(
                        dict.fromkeys(
                            str(int(v)) for v in x
                            if pd.notna(v)
                        )
                    )
                )
            )
        )
    else:
        topic_evidence = pd.DataFrame(
            columns=[
                "company", "file_name", "topic",
                "evidence_count", "score_0_3",
                "evidence_pages"
            ]
        )

    # Tạo đủ 12 chủ đề cho mỗi báo cáo
    topic_grid = reports.merge(
        pd.DataFrame({"topic": TOPICS}),
        how="cross"
    )

    detail_df = topic_grid.merge(
        topic_evidence,
        on=["company", "file_name", "topic"],
        how="left"
    )

    detail_df["evidence_count"] = (
        detail_df["evidence_count"]
        .fillna(0)
        .astype(int)
    )

    detail_df["score_0_3"] = (
        detail_df["score_0_3"]
        .fillna(0)
        .astype(int)
    )

    detail_df["evidence_pages"] = (
        detail_df["evidence_pages"]
        .fillna("")
    )

    detail_df["pillar"] = (
        detail_df["topic"].map(PILLAR_MAP)
    )

    detail_df["review_flag"] = np.where(
        detail_df["evidence_count"].eq(0),
        "Cần kiểm tra khả năng bỏ sót bằng chứng",
        "Cần kiểm định điểm tự động"
    )

    # ======================================
    # 4. PILLAR SCORES
    # ======================================

    pillar_topic_counts = {
        pillar: sum(
            PILLAR_MAP[t] == pillar
            for t in TOPICS
        )
        for pillar in ["E", "S", "G"]
    }

    pillar_scores = (
        detail_df.groupby(
            ["company", "file_name", "pillar"],
            as_index=False
        )
        .agg(
            pillar_total=("score_0_3", "sum")
        )
    )

    pillar_scores["pillar_max"] = (
        pillar_scores["pillar"]
        .map(pillar_topic_counts) * 3
    )

    pillar_scores["pillar_score"] = (
        pillar_scores["pillar_total"]
        / pillar_scores["pillar_max"] * 100
    ).round(2)

    pillar_wide = pillar_scores.pivot(
        index=["company", "file_name"],
        columns="pillar",
        values="pillar_score"
    ).reset_index()

    pillar_wide.columns.name = None

    pillar_wide = pillar_wide.rename(
        columns={
            "E": "E_score",
            "S": "S_score",
            "G": "G_score"
        }
    )

    # ======================================
    # 5. OVERALL ESG SCORE
    # ======================================

    summary_df = (
        detail_df.groupby(
            ["company", "file_name"],
            as_index=False
        )
        .agg(
            total_score=("score_0_3", "sum"),
            topics_with_evidence=(
                "evidence_count",
                lambda x: int((x > 0).sum())
            )
        )
    )

    summary_df["ESG_score"] = (
        summary_df["total_score"] / 36 * 100
    ).round(2)

    summary_df = summary_df.merge(
        pillar_wide,
        on=["company", "file_name"],
        how="left"
    )

    summary_df["Rank"] = (
        summary_df["ESG_score"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    return (
        summary_df,
        detail_df,
        evidence_df
    )
