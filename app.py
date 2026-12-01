
import os
import re
import sys
import hashlib

import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
# ==========================================
# ESG PILLAR COLORS
# ==========================================

PILLAR_COLORS = {
    "E": "#2E8B57",  # Xanh lá
    "S": "#2878B5",  # Xanh dương
    "G": "#F39C12"   # Cam
}

PILLAR_NAMES = {
    "E": "Environmental",
    "S": "Social",
    "G": "Governance"
}
# ==========================================
# 1. CONFIGURATION
# ==========================================

# Thư mục chứa app.py.
# Khi chạy trên Colab: thường là /content/drive/MyDrive/ESG_Streamlit
# Khi deploy Streamlit Community Cloud: là thư mục gốc của repository.
APP_DIR = os.path.dirname(os.path.abspath(__file__))

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# Ưu tiên dữ liệu trong thư mục data/ của repository.
# Giữ đường dẫn Google Drive làm phương án dự phòng để app vẫn chạy trên Colab.
SUMMARY_CANDIDATES = [
    os.path.join(APP_DIR, "data", "ESG_summary_score.xlsx"),
    os.path.join(APP_DIR, "ESG_summary_score.xlsx"),
    "/content/drive/MyDrive/ESG_summary_score.xlsx"
]

DETAIL_CANDIDATES = [
    os.path.join(APP_DIR, "data", "ESG_topic_score_detail.xlsx"),
    os.path.join(APP_DIR, "ESG_topic_score_detail.xlsx"),
    "/content/drive/MyDrive/ESG_topic_score_detail.xlsx"
]

SUMMARY_PATH = next(
    (path for path in SUMMARY_CANDIDATES if os.path.exists(path)),
    SUMMARY_CANDIDATES[0]
)

DETAIL_PATH = next(
    (path for path in DETAIL_CANDIDATES if os.path.exists(path)),
    DETAIL_CANDIDATES[0]
)

UPLOAD_DIR = os.path.join(APP_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Streamlit Community Cloud lưu Secrets trong st.secrets,
# trong khi model_inference.py đang đọc HF_TOKEN bằng os.getenv().
# Đưa Secrets vào environment trước khi import model_inference.
try:
    if not os.getenv("HF_TOKEN") and "HF_TOKEN" in st.secrets:
        os.environ["HF_TOKEN"] = str(st.secrets["HF_TOKEN"])

    if (
        not os.getenv("HF_MODEL_REPO_ID")
        and "HF_MODEL_REPO_ID" in st.secrets
    ):
        os.environ["HF_MODEL_REPO_ID"] = str(
            st.secrets["HF_MODEL_REPO_ID"]
        )
except Exception:
    # Khi chạy local/Colab không cấu hình Streamlit Secrets,
    # app vẫn tiếp tục dùng biến môi trường hoặc giá trị mặc định.
    pass

# ==========================================
# 2. IMPORT MODULES
# ==========================================

from processing import (
    extract_pdf_pages,
    build_sentence_dataframe
)

from model_inference import (
    load_models,
    analyze_sentences,
    MODEL1_ID2LABEL
)

from xai_explainer import (
    explain_shap_for_text,
    build_shap_highlight_html
)

from esg_scoring import calculate_esg_scores

# ============================================================
# 3. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ESG Disclosure Analysis",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def get_esg_models():
    return load_models()


@st.cache_data
def load_data():

    if not os.path.exists(SUMMARY_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy file: {SUMMARY_PATH}"
        )

    if not os.path.exists(DETAIL_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy file: {DETAIL_PATH}"
        )

    summary = pd.read_excel(SUMMARY_PATH)
    detail = pd.read_excel(DETAIL_PATH)

    summary.columns = summary.columns.astype(str).str.strip()
    detail.columns = detail.columns.astype(str).str.strip()

    required_summary = [
        "Xếp hạng",
        "Ngân hàng",
        "Tên báo cáo",
        "Điểm E",
        "Điểm S",
        "Điểm G",
        "Điểm thô",
        "Điểm ESG",
        "Số chủ đề có bằng chứng"
    ]

    required_detail = [
        "Ngân hàng",
        "Tên báo cáo",
        "Chủ đề ESG",
        "Trụ cột",
        "Số câu bằng chứng",
        "Điểm chủ đề",
        "Trang bằng chứng"
    ]

    missing_summary = [
        c for c in required_summary
        if c not in summary.columns
    ]

    missing_detail = [
        c for c in required_detail
        if c not in detail.columns
    ]

    if missing_summary:
        raise ValueError(
            f"File summary thiếu các cột: {missing_summary}"
        )

    if missing_detail:
        raise ValueError(
            f"File detail thiếu các cột: {missing_detail}"
        )

    numeric_cols = [
        "Xếp hạng",
        "Điểm E",
        "Điểm S",
        "Điểm G",
        "Điểm thô",
        "Điểm ESG",
        "Số chủ đề có bằng chứng"
    ]

    for col in numeric_cols:
        summary[col] = pd.to_numeric(
            summary[col], errors="coerce"
        )

    for col in ["Điểm chủ đề", "Số câu bằng chứng"]:
        detail[col] = pd.to_numeric(
            detail[col], errors="coerce"
        )

    summary["Ngân hàng"] = (
        summary["Ngân hàng"].astype(str).str.strip().str.upper()
    )

    detail["Ngân hàng"] = (
        detail["Ngân hàng"].astype(str).str.strip().str.upper()
    )

    summary["Năm"] = (
        summary["Tên báo cáo"].astype(str)
        .str.extract(r"(\d{4})")[0]
    )

    detail["Năm"] = (
        detail["Tên báo cáo"].astype(str)
        .str.extract(r"(\d{4})")[0]
    )

    return summary, detail

# ============================================================
# XAI DISPLAY FUNCTIONS
# ============================================================

def render_shap_explanation(
    sentence,
    tokenizer,
    model,
    predicted_label,
    id2label,
    confidence,
    model_name
):

    st.markdown(f"#### Giải thích dự đoán - {model_name}")

    # Xác định ID của lớp được dự đoán
    label_to_id = {
        str(label): int(idx)
        for idx, label in id2label.items()
    }

    if predicted_label not in label_to_id:

        st.error(
            f"Không tìm thấy ID của nhãn {predicted_label}."
        )
        return

    target_class_id = label_to_id[predicted_label]

    st.write("**Câu được lựa chọn:**")
    st.info(sentence)

    c1, c2 = st.columns(2)

    c1.metric(
        "Nhãn dự đoán",
        str(predicted_label)
    )

    c2.metric(
        "Độ tin cậy",
        f"{confidence * 100:.2f}%"
    )

    with st.spinner(
        f"Đang tính SHAP cho {model_name}..."
    ):

        shap_df = explain_shap_for_text(
            text=sentence,
            tokenizer=tokenizer,
            model=model,
            target_class_id=target_class_id
        )
        # ==========================================
        # ==========================================
        # HIGHLIGHT WORD/PHRASE-LEVEL SHAP
        # ==========================================

        st.markdown("**Câu được tô sáng theo mức độ đóng góp**")

        highlighted_html = build_shap_highlight_html(
            text=sentence,
            shap_df=shap_df
        )

        st.markdown(
            f"""
            <div style="
                background-color: white;
                padding: 18px;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                font-size: 16px;
                line-height: 2.3;
                text-align: justify;
            ">
                {highlighted_html}
            </div>
            """,
            unsafe_allow_html=True
        )

        # Chú thích màu
                # CHÚ THÍCH MÀU SHAP
        legend_html = """
<div style="display:flex; align-items:center; gap:24px; flex-wrap:wrap; margin-top:12px; font-size:13px;">
    <div style="display:flex; align-items:center; gap:8px;">
        <span style="display:inline-block; width:18px; height:14px; background:rgba(249,115,22,0.7); border-radius:4px;"></span>
        <span><b>Cam:</b> Tăng xác suất lớp dự đoán</span>
    </div>
    <div style="display:flex; align-items:center; gap:8px;">
        <span style="display:inline-block; width:18px; height:14px; background:rgba(56,163,165,0.7); border-radius:4px;"></span>
        <span><b>Teal:</b> Giảm xác suất lớp dự đoán</span>
    </div>
</div>
"""

        st.markdown(
            legend_html,
            unsafe_allow_html=True
        )

        # ==========================================
        # SHAP CONTRIBUTION CHART
        # ==========================================

        st.markdown("**Mức độ đóng góp của từng từ/cụm từ**")

        plot_df = shap_df.sort_values(
            "abs_shap",
            ascending=True
        ).copy()

        plot_df["Hướng tác động"] = np.where(
            plot_df["shap_value"] >= 0,
            "Ủng hộ dự đoán",
            "Làm giảm xác suất lớp"
        )

        fig = px.bar(
            plot_df,
            x="shap_value",
            y="word",
            color="Hướng tác động",
            orientation="h",
            color_discrete_map={
                "Ủng hộ dự đoán": "#F97316",
                "Làm giảm xác suất lớp": "#38A3A5"
            },
            hover_data={
                "shap_value": ":.6f",
                "abs_shap": ":.6f",
                "word": True,
                "Hướng tác động": True
            }
        )

        fig.update_traces(
            marker_line_width=0,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "SHAP value: %{x:.6f}"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            title={
                "text": f"SHAP Feature Contribution - {model_name}",
                "x": 0.5,
                "xanchor": "center",
                "font": {
                    "size": 20,
                    "color": "#173F35"
                }
            },
            xaxis_title="SHAP value",
            yaxis_title="Từ / cụm từ",
            plot_bgcolor="white",
            paper_bgcolor="white",
            height=max(350, len(plot_df) * 30),
            showlegend=True,
            legend_title="Hướng tác động",
            margin=dict(l=30, r=40, t=80, b=50),
            xaxis=dict(
                showgrid=True,
                gridcolor="#E8EDF2",
                zeroline=False
            ),
            yaxis=dict(
                categoryorder="array",
                categoryarray=plot_df["word"].tolist()
            )
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="#64748B"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"shap_chart_{model_name}"
        )

        # ==========================================
        # SHAP DETAIL TABLE
        # ==========================================

        display_df = shap_df[
            ["word", "shap_value", "contribution"]
        ].copy()

        display_df = display_df.rename(
            columns={
                "word": "Từ / cụm từ",
                "shap_value": "SHAP value",
                "contribution": "Đóng góp"
            }
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "SHAP value dương cho thấy đơn vị từ/cụm từ làm tăng "
            "xác suất của lớp đang được giải thích; SHAP value âm "
            "cho thấy làm giảm xác suất lớp đó. Độ lớn tuyệt đối "
            "của SHAP thể hiện mức độ đóng góp trong phép giải thích."
        )



# ============================================================
# 4. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

/* Nền chính */
.main {
    background-color: #F8FAFC;
}

/* Khoảng cách nội dung */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Căn giữa tiêu đề trang và tiêu đề các mục */
h1, h2, h3 {
    color: #173F35;
    text-align: center !important;
}

/* Các thẻ chỉ số */
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E5E7EB;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #F1F5F3;
}

/* Nút bấm */
.stButton button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. LOAD HISTORICAL DATA
# ============================================================

try:
    summary, detail = load_data()

except Exception as e:
    st.error(f"Không thể tải dữ liệu ESG: {e}")
    st.stop()


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🌱 ESG ANALYSIS")
st.sidebar.caption("Vietnamese Commercial Banks")
st.sidebar.divider()

page = st.sidebar.radio(
    "ĐIỀU HƯỚNG",
    [
        "Dashboard tổng quan",
        "Xếp hạng ESG",
        "Phân tích chủ đề ESG",
        "Tải báo cáo & xử lý"
    ]
)


# ============================================================
# 7. GLOBAL FILTERS
# ============================================================

st.sidebar.divider()
st.sidebar.subheader("BỘ LỌC DỮ LIỆU")

years = sorted(
    summary["Năm"].dropna().unique().tolist()
)

banks = sorted(
    summary["Ngân hàng"].dropna().unique().tolist()
)

selected_years = st.sidebar.multiselect(
    "Năm báo cáo",
    years,
    default=years
)

selected_banks = st.sidebar.multiselect(
    "Ngân hàng",
    banks,
    default=banks
)

filtered_summary = summary[
    summary["Năm"].isin(selected_years)
    & summary["Ngân hàng"].isin(selected_banks)
].copy()

filtered_detail = detail[
    detail["Năm"].isin(selected_years)
    & detail["Ngân hàng"].isin(selected_banks)
].copy()


# ============================================================
# PAGE 1 - DASHBOARD OVERVIEW
# ============================================================


# ============================================================
# PAGE 1 - ESG DISCLOSURE DASHBOARD
# ============================================================

if page == "Dashboard tổng quan":

    st.title("🌱 ESG Disclosure Dashboard")

    st.markdown(
        "Đánh giá mức độ công bố thông tin ESG "
        "của các ngân hàng thương mại Việt Nam."
    )

    if filtered_summary.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc.")
        st.stop()

    # ========================================================
    # 1. OVERVIEW METRICS
    # ========================================================

    st.subheader("Tổng quan dữ liệu")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Số ngân hàng",
        filtered_summary["Ngân hàng"].nunique()
    )

    c2.metric(
        "Số báo cáo",
        len(filtered_summary)
    )

    c3.metric(
        "Điểm ESG trung bình",
        f"{filtered_summary['Điểm ESG'].mean():.2f}"
    )

    c4.metric(
        "Điểm ESG cao nhất",
        f"{filtered_summary['Điểm ESG'].max():.2f}"
    )

    st.divider()

    # ========================================================
    # 2. ESG DISCLOSURE SCORE RANKING
    # ========================================================

    st.header("1. Xếp hạng mức độ công bố ESG")

    st.caption(
        "So sánh điểm ESG tổng hợp giữa các ngân hàng "
        "trong cùng một năm báo cáo."
    )

    ranking_years = sorted(
        filtered_summary["Năm"].dropna().unique().tolist(),
        reverse=True
    )

    if ranking_years:

        ranking_year = st.selectbox(
            "Chọn năm báo cáo để xếp hạng",
            ranking_years,
            key="dashboard_ranking_year"
        )

        ranking_df = filtered_summary[
            filtered_summary["Năm"] == ranking_year
        ].copy()

        ranking_df["Điểm ESG"] = pd.to_numeric(
            ranking_df["Điểm ESG"],
            errors="coerce"
        )

        # Loại điểm bằng 0 và dữ liệu thiếu
        ranking_df = ranking_df[
            (ranking_df["Điểm ESG"] > 0)
            & ranking_df["Điểm ESG"].notna()
        ].copy()

        # Mỗi ngân hàng chỉ lấy một báo cáo trong năm
        ranking_df = ranking_df.drop_duplicates(
            subset=["Ngân hàng"],
            keep="first"
        )

        ranking_df = ranking_df.sort_values(
            "Điểm ESG",
            ascending=True
        ).reset_index(drop=True)

        if not ranking_df.empty:

            mean_score = ranking_df["Điểm ESG"].mean()
            max_score = ranking_df["Điểm ESG"].max()
            q75 = ranking_df["Điểm ESG"].quantile(0.75)

            ranking_df["Nhóm"] = [
                "Cao nhất" if score == max_score
                else "Nhóm cao" if score >= q75
                else "Các ngân hàng còn lại"
                for score in ranking_df["Điểm ESG"]
            ]

            color_map = {
                "Cao nhất": "#123B5D",
                "Nhóm cao": "#2878A5",
                "Các ngân hàng còn lại": "#A9C5D8"
            }

            fig_ranking = px.bar(
                ranking_df,
                x="Điểm ESG",
                y="Ngân hàng",
                orientation="h",
                color="Nhóm",
                color_discrete_map=color_map,
                text=ranking_df["Điểm ESG"].map(
                    lambda x: f"{x:.2f}"
                ),
                hover_data=[
                    "Tên báo cáo",
                    "Điểm E",
                    "Điểm S",
                    "Điểm G"
                ],
                category_orders={
                    "Ngân hàng": ranking_df["Ngân hàng"].tolist()
                }
            )

            fig_ranking.update_traces(
                textposition="outside",
                cliponaxis=False,
                marker_line_width=0
            )

            fig_ranking.add_vline(
                x=mean_score,
                line_dash="dash",
                line_color="#D97736",
                line_width=2,
                annotation_text=f"Mean = {mean_score:.2f}",
                annotation_position="top"
            )

            fig_ranking.update_layout(
                title={
                    "text": (
                        "ESG Disclosure Score by Bank"
                        f"<br><sup>Vietnamese Commercial Banks | {ranking_year}</sup>"
                    ),
                    "x": 0,
                    "font": {
                        "size": 20,
                        "color": "#123B5D"
                    }
                },
                xaxis_title="ESG Disclosure Score (0–100)",
                yaxis_title="",
                xaxis_range=[0, 105],
                xaxis=dict(
                    dtick=10,
                    showgrid=True,
                    gridcolor="#E8EDF2",
                    zeroline=False
                ),
                yaxis=dict(
                    showgrid=False
                ),
                plot_bgcolor="white",
                paper_bgcolor="white",
                height=max(450, len(ranking_df) * 42),
                legend_title="Nhóm điểm",
                margin=dict(l=20, r=70, t=100, b=50)
            )

            st.plotly_chart(
                fig_ranking,
                use_container_width=True
            )

            st.caption(
                f"Điểm ESG trung bình: {mean_score:.2f}/100. "
                f"Số ngân hàng có điểm lớn hơn 0: {len(ranking_df)}."
            )

        else:
            st.info("Không có ngân hàng có điểm ESG lớn hơn 0.")

    st.divider()

    # ========================================================
    # 3. ESG DISCLOSURE FREQUENCY BY TOPIC
    # ========================================================

    st.header("2. Tần suất công bố thông tin theo chủ đề ESG")

    st.caption(
        "Tổng hợp số lượng câu bằng chứng được phân loại "
        "vào từng chủ đề ESG trong các báo cáo được lựa chọn."
    )

    if not filtered_detail.empty:

        topic_plot = filtered_detail.copy()

        topic_plot["Số câu bằng chứng"] = pd.to_numeric(
            topic_plot["Số câu bằng chứng"],
            errors="coerce"
        ).fillna(0)

        topic_frequency = (
            topic_plot.groupby("Chủ đề ESG", as_index=False)
            ["Số câu bằng chứng"]
            .sum()
        )

        topic_frequency = topic_frequency.sort_values(
            "Số câu bằng chứng",
            ascending=True
        ).reset_index(drop=True)

        max_frequency = topic_frequency[
            "Số câu bằng chứng"
        ].max()

        topic_frequency["Nhóm"] = [
            "Cao nhất" if value == max_frequency
            else "Các chủ đề còn lại"
            for value in topic_frequency["Số câu bằng chứng"]
        ]

        fig_frequency = px.bar(
            topic_frequency,
            x="Số câu bằng chứng",
            y="Chủ đề ESG",
            orientation="h",
            color="Nhóm",
            color_discrete_map={
                "Cao nhất": "#123B5D",
                "Các chủ đề còn lại": "#A9C5D8"
            },
            text=topic_frequency["Số câu bằng chứng"].map(
                lambda x: f"{x:,.0f}"
            )
        )

        fig_frequency.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        fig_frequency.update_layout(
            title={
                "text": (
                    "ESG Disclosure Frequency by Topic"
                    "<br><sup>Topic-level Disclosure Assessment</sup>"
                ),
                "x": 0,
                "font": {
                    "size": 20,
                    "color": "#123B5D"
                }
            },
            xaxis_title="Number of Evidence Sentences",
            yaxis_title="",
            plot_bgcolor="white",
            paper_bgcolor="white",
            height=650,
            showlegend=False,
            margin=dict(l=20, r=65, t=100, b=50),
            xaxis=dict(
                showgrid=True,
                gridcolor="#E8EDF2"
            )
        )

        st.plotly_chart(
            fig_frequency,
            use_container_width=True
        )

        st.caption(
            f"Tổng số câu bằng chứng: "
            f"{topic_frequency['Số câu bằng chứng'].sum():,.0f}."
        )

    st.divider()

    # ========================================================
    # 4. ESG DISCLOSURE HEATMAP
    # ========================================================

    st.header("3. Bản đồ nhiệt mức độ công bố ESG")

    st.caption(
        "So sánh điểm công bố của các ngân hàng "
        "theo từng chủ đề ESG trên thang điểm từ 0 đến 3."
    )

    if not filtered_detail.empty:

        heatmap_df = filtered_detail.copy()

        # Loại Home Credit
        heatmap_df["_bank_key"] = (
            heatmap_df["Ngân hàng"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace(" ", "", regex=False)
        )

        heatmap_df = heatmap_df[
            heatmap_df["_bank_key"] != "HOMECREDIT"
        ].copy()

        heatmap_df["Điểm chủ đề"] = pd.to_numeric(
            heatmap_df["Điểm chủ đề"],
            errors="coerce"
        )

        # Tổng hợp điểm theo ngân hàng và chủ đề
        # Nếu chọn nhiều năm: lấy điểm trung bình các báo cáo
        heatmap_data = heatmap_df.pivot_table(
            index="Ngân hàng",
            columns="Chủ đề ESG",
            values="Điểm chủ đề",
            aggfunc="mean"
        )

        if not heatmap_data.empty:

            # Sắp xếp ngân hàng theo điểm trung bình
            heatmap_data["_Average"] = heatmap_data.mean(axis=1)

            heatmap_data = heatmap_data.sort_values(
                "_Average",
                ascending=False
            )

            heatmap_data = heatmap_data.drop(
                columns=["_Average"]
            )

            # Sắp xếp chủ đề theo điểm trung bình
            topic_order = (
                heatmap_data.mean(axis=0)
                .sort_values(ascending=False)
                .index
            )

            heatmap_data = heatmap_data[topic_order]

            fig_heatmap = px.imshow(
                heatmap_data,
                color_continuous_scale="Blues",
                zmin=0,
                zmax=3,
                aspect="auto",
                text_auto=".2f",
                labels={
                    "x": "ESG Disclosure Topics",
                    "y": "Commercial Banks",
                    "color": "Disclosure Score"
                }
            )

            fig_heatmap.update_layout(
                title={
                    "text": (
                        "ESG Disclosure Heatmap by Bank and Topic"
                        "<br><sup>Topic-level Score (0–3)</sup>"
                    ),
                    "x": 0,
                    "font": {
                        "size": 20,
                        "color": "#123B5D"
                    }
                },
                plot_bgcolor="white",
                paper_bgcolor="white",
                height=max(500, len(heatmap_data) * 38),
                margin=dict(l=20, r=30, t=100, b=150),
                xaxis=dict(
                    tickangle=-45,
                    side="bottom"
                ),
                yaxis=dict(
                    autorange="reversed"
                )
            )

            fig_heatmap.update_traces(
                xgap=2,
                ygap=2,
                hovertemplate=(
                    "Ngân hàng: %{y}<br>"
                    "Chủ đề: %{x}<br>"
                    "Điểm: %{z:.2f}/3"
                    "<extra></extra>"
                )
            )

            st.plotly_chart(
                fig_heatmap,
                use_container_width=True
            )

            st.caption(
                "Ô trống thể hiện chưa có dữ liệu điểm tương ứng, "
                "không mặc định đồng nghĩa với điểm 0."
            )

    st.divider()

    # ========================================================
    # 5. DATA TABLE
    # ========================================================

    st.header("4. Bảng tổng hợp kết quả đánh giá")

    display_cols = [
        "Xếp hạng",
        "Ngân hàng",
        "Tên báo cáo",
        "Điểm E",
        "Điểm S",
        "Điểm G",
        "Điểm ESG",
        "Số chủ đề có bằng chứng"
    ]

    display_df = filtered_summary[
        display_cols
    ].sort_values(
        "Điểm ESG",
        ascending=False
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )



# ============================================================
# PAGE 2 - ESG RANKING
# ============================================================

elif page == "Xếp hạng ESG":

    st.title("🏆 Xếp hạng mức độ công bố ESG")

    if filtered_summary.empty:
        st.warning("Không có dữ liệu phù hợp.")
        st.stop()

    ranking = filtered_summary.sort_values(
        "Điểm ESG", ascending=False
    ).copy()

    ranking["Thứ hạng hiển thị"] = range(
        1, len(ranking) + 1
    )

    fig = px.bar(
        ranking,
        x="Điểm ESG",
        y="Ngân hàng",
        color="Điểm ESG",
        orientation="h",
        hover_data=[
            "Tên báo cáo",
            "Điểm E",
            "Điểm S",
            "Điểm G"
        ],
        title="Xếp hạng ESG"
    )

    fig.update_layout(
        xaxis_range=[0, 100],
        yaxis={"categoryorder": "total ascending"},
        plot_bgcolor="white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Chi tiết xếp hạng")

    ranking_cols = [
        "Thứ hạng hiển thị",
        "Ngân hàng",
        "Tên báo cáo",
        "Điểm E",
        "Điểm S",
        "Điểm G",
        "Điểm thô",
        "Điểm ESG"
    ]

    st.dataframe(
        ranking[ranking_cols],
        use_container_width=True,
        hide_index=True
    )

    csv = ranking.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        "Tải bảng xếp hạng CSV",
        data=csv,
        file_name="ESG_ranking.csv",
        mime="text/csv"
    )


# ============================================================
# PAGE 3 - ESG TOPIC ANALYSIS
# ============================================================

elif page == "Phân tích chủ đề ESG":

    st.title("📊 Phân tích 12 chủ đề ESG")

    if filtered_detail.empty:
        st.warning("Không có dữ liệu phù hợp.")
        st.stop()

    selected_bank = st.selectbox(
        "Chọn ngân hàng",
        sorted(filtered_detail["Ngân hàng"].unique())
    )

    bank_detail = filtered_detail[
        filtered_detail["Ngân hàng"] == selected_bank
    ].copy()

    selected_report = st.selectbox(
        "Chọn báo cáo",
        sorted(bank_detail["Tên báo cáo"].unique())
    )

    report_detail = bank_detail[
        bank_detail["Tên báo cáo"] == selected_report
    ].copy()

    st.subheader("Điểm công bố theo chủ đề")

    fig_topic = px.bar(
        report_detail.sort_values("Điểm chủ đề"),
        x="Điểm chủ đề",
        y="Chủ đề ESG",
        color="Trụ cột",
        color_discrete_map=PILLAR_COLORS,
        orientation="h",
        hover_data=[
            "Số câu bằng chứng",
            "Trang bằng chứng"
        ],
        title="ESG Topic Disclosure Score"
    )

    fig_topic.update_layout(
        xaxis_title="Điểm chủ đề (0–3)",
        yaxis_title="",
        xaxis_range=[0, 3],
        plot_bgcolor="white"
    )

    st.plotly_chart(fig_topic, use_container_width=True)

    st.subheader("Số lượng câu bằng chứng")

    fig_evidence = px.bar(
        report_detail.sort_values("Số câu bằng chứng"),
        x="Số câu bằng chứng",
        y="Chủ đề ESG",
        color="Trụ cột",
        color_discrete_map=PILLAR_COLORS,
        orientation="h",
        title="Evidence Count by ESG Topic"
    )

    st.plotly_chart(fig_evidence, use_container_width=True)

    st.subheader("Chi tiết kết quả")

    st.dataframe(
        report_detail[
            [
                "Ngân hàng",
                "Tên báo cáo",
                "Chủ đề ESG",
                "Trụ cột",
                "Số câu bằng chứng",
                "Điểm chủ đề",
                "Trang bằng chứng"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# PAGE 4 - UPLOAD AND PROCESS PDF
# ============================================================

elif page == "Tải báo cáo & xử lý":

    st.title("📄 Tải báo cáo ESG và xử lý dữ liệu")

    st.markdown(
        "Tải báo cáo phát triển bền vững hoặc báo cáo thường niên "
        "để trích xuất nội dung, phân loại ESG và phân tích bằng AI."
    )

    st.divider()

    # --------------------------------------------------------
    # 4.1 REPORT INFORMATION
    # --------------------------------------------------------

    st.subheader("1. Thông tin báo cáo")

    col1, col2 = st.columns(2)

    with col1:

        company = st.text_input(
            "Tên ngân hàng",
            placeholder="Ví dụ: ACB"
        )

        report_type = st.selectbox(
            "Loại báo cáo",
            [
                "Báo cáo phát triển bền vững",
                "Báo cáo ESG",
                "Báo cáo thường niên"
            ]
        )

    with col2:

        pdf_type = st.selectbox(
            "Định dạng PDF",
            [
                "PDF điện tử",
                "PDF scan"
            ]
        )

        uploaded_file = st.file_uploader(
            "Tải báo cáo PDF",
            type=["pdf"],
            key="pdf_uploader"
        )

    # --------------------------------------------------------
    # 4.2 RESET OLD RESULTS WHEN PDF CHANGES
    # --------------------------------------------------------

    if uploaded_file is not None:

        current_signature = hashlib.md5(
            uploaded_file.getvalue()
        ).hexdigest()

        if st.session_state.get("pdf_signature") != current_signature:

            for key in [
                "pages_df",
                "sentences_df",
                "ai_result_df",
                "score_summary",
                "score_detail",
                "score_evidence",
                "xai_model1_sentence",
                "xai_model2_sentence"
            ]:
                st.session_state.pop(key, None)

            st.session_state["pdf_signature"] = current_signature

    # --------------------------------------------------------
    # 4.3 EXTRACT PDF
    # --------------------------------------------------------

    st.divider()
    st.subheader("2. Trích xuất nội dung PDF")

    if uploaded_file is not None:

        st.success(f"Đã tải lên: {uploaded_file.name}")

        st.write(
            f"Dung lượng: {uploaded_file.size / 1024:.2f} KB"
        )

        if st.button(
            "Bắt đầu trích xuất",
            type="primary",
            key="extract_pdf"
        ):

            if not company.strip():

                st.error("Vui lòng nhập tên ngân hàng.")

            else:

                try:

                    pdf_bytes = uploaded_file.getvalue()

                    safe_name = re.sub(
                        r"[^a-zA-Z0-9_.-]",
                        "_",
                        uploaded_file.name
                    )

                    save_path = os.path.join(
                        UPLOAD_DIR,
                        safe_name
                    )

                    with open(save_path, "wb") as f:
                        f.write(pdf_bytes)

                    with st.spinner(
                        "Đang trích xuất nội dung PDF..."
                    ):

                        pages_df = extract_pdf_pages(
                            pdf_bytes,
                            pdf_type
                        )

                    sentences_df = build_sentence_dataframe(
                        pages_df,
                        company.strip().upper(),
                        uploaded_file.name,
                        report_type
                    )

                    st.session_state["pages_df"] = pages_df
                    st.session_state["sentences_df"] = sentences_df
                    st.session_state["current_pdf"] = uploaded_file.name

                    for key in [
                        "ai_result_df",
                        "score_summary",
                        "score_detail",
                        "score_evidence"
                    ]:
                        st.session_state.pop(key, None)

                    st.success(
                        "Trích xuất và tách câu thành công!"
                    )

                except Exception as e:

                    st.error(f"Lỗi xử lý PDF: {e}")

    # --------------------------------------------------------
    # 4.4 EXTRACTION RESULTS
    # --------------------------------------------------------

    if "pages_df" in st.session_state:

        pages_df = st.session_state["pages_df"]
        sentences_df = st.session_state["sentences_df"]

        st.divider()
        st.subheader("3. Kết quả trích xuất")

        c1, c2, c3 = st.columns(3)

        c1.metric("Số trang", len(pages_df))

        c2.metric("Số câu trích xuất", len(sentences_df))

        c3.metric(
            "Số trang có nội dung",
            int((pages_df["text_length"] > 0).sum())
        )

        st.subheader("Kết quả theo trang")

        st.dataframe(
            pages_df[
                [
                    "page",
                    "text_length",
                    "extraction_method",
                    "text"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Kết quả tách câu")

        if not sentences_df.empty:

            st.dataframe(
                sentences_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "Không tìm thấy câu văn phù hợp trong báo cáo."
            )

        # Download extraction results

        st.subheader("4. Tải dữ liệu trích xuất")

        page_csv = pages_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        sentence_csv = sentences_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Tải dữ liệu theo trang",
                data=page_csv,
                file_name="ESG_extracted_pages.csv",
                mime="text/csv"
            )

        with col2:

            st.download_button(
                "Tải dữ liệu theo câu",
                data=sentence_csv,
                file_name="ESG_extracted_sentences.csv",
                mime="text/csv"
            )

        # ----------------------------------------------------
        # 4.5 AI ANALYSIS
        # ----------------------------------------------------

        st.divider()
        st.subheader("5. Phân loại nội dung bằng PhoBERT")

        st.write(
            f"Tổng số câu đã trích xuất: "
            f"**{len(sentences_df):,} câu**"
        )

        if st.button(
            "🚀 Phân tích bằng AI",
            type="primary",
            use_container_width=True,
            key="run_ai"
        ):

            if sentences_df.empty:

                st.warning("Không có câu để phân tích.")

            else:

                try:

                    with st.spinner(
                        "Đang tải hai model và phân tích nội dung..."
                    ):

                        models = get_esg_models()

                        ai_result = analyze_sentences(
                            sentences_df,
                            models
                        )

                        st.session_state["ai_result_df"] = ai_result

                    st.success("Phân tích hoàn tất!")

                except Exception as e:

                    st.error(
                        f"Lỗi khi phân tích bằng AI: {e}"
                    )

        # ----------------------------------------------------
        # 4.6 DISPLAY AI RESULTS
        # ----------------------------------------------------

        if "ai_result_df" in st.session_state:

            ai_result = st.session_state["ai_result_df"]

            st.divider()
            st.subheader("6. Kết quả phân loại ESG")

            if "ESG_label" not in ai_result.columns:

                st.error("Kết quả không có cột ESG_label.")

            else:

                esg_counts = (
                    ai_result["ESG_label"]
                    .value_counts()
                    .reindex(
                        ["E", "S", "G", "OTHER"],
                        fill_value=0
                    )
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Environmental (E)", int(esg_counts["E"]))
                c2.metric("Social (S)", int(esg_counts["S"]))
                c3.metric("Governance (G)", int(esg_counts["G"]))
                c4.metric("OTHER", int(esg_counts["OTHER"]))

                # ==========================================
                # ESG PILLAR DISTRIBUTION CHART
                # ==========================================

                # Tạo DataFrame thống kê
                esg_chart_df = (
                    esg_counts.rename_axis("Trụ cột")
                    .reset_index(name="Số câu")
                )

                # Tên hiển thị đầy đủ
                pillar_display_names = {
                    "E": "E · Environmental",
                    "S": "S · Social",
                    "G": "G · Governance",
                    "OTHER": "OTHER · Ngoài ESG"
                }

                # Bổ sung tên và tỷ lệ
                esg_chart_df["Tên trụ cột"] = (
                    esg_chart_df["Trụ cột"]
                    .map(pillar_display_names)
                )

                total_sentences = esg_chart_df["Số câu"].sum()

                esg_chart_df["Tỷ lệ"] = (
                    esg_chart_df["Số câu"] / total_sentences * 100
                    if total_sentences > 0
                    else 0
                )

                esg_chart_df["Nhãn"] = esg_chart_df.apply(
                    lambda row: (
                        f"{row['Số câu']:,.0f} câu "
                        f"({row['Tỷ lệ']:.1f}%)"
                    ),
                    axis=1
                )

                # Sắp xếp số câu giảm dần
                esg_chart_df = esg_chart_df.sort_values(
                    "Số câu",
                    ascending=True
                )

                # Bảng màu
                ESG_CHART_COLORS = {
                    "E · Environmental": "#238B57",
                    "S · Social": "#2878B5",
                    "G · Governance": "#F39C12",
                    "OTHER · Ngoài ESG": "#E99A9A"
                }

                # Vẽ biểu đồ thanh ngang
                fig_esg = px.bar(
                    esg_chart_df,
                    x="Số câu",
                    y="Tên trụ cột",
                    color="Tên trụ cột",
                    orientation="h",
                    text="Nhãn",
                    color_discrete_map=ESG_CHART_COLORS,
                    hover_data={
                        "Số câu": ":,.0f",
                        "Tỷ lệ": ":.2f",
                        "Tên trụ cột": False,
                        "Nhãn": False
                    }
                )

                # Định dạng thanh
                fig_esg.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    marker_line_width=0,
                    textfont=dict(
                        size=13,
                        color="#334155"
                    ),
                    width=0.55,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Số câu: %{x:,.0f}<br>"
                        "<extra></extra>"
                    )
                )

                # Định dạng tổng thể
                fig_esg.update_layout(
                    title={
                        "text": (
                            "Phân bố câu theo trụ cột ESG"
                            "<br><sup>ESG Classification Distribution</sup>"
                        ),
                        "x": 0.5,
                        "xanchor": "center",
                        "font": {
                            "size": 21,
                            "color": "#173F35"
                        }
                    },

                    xaxis_title="Số lượng câu",
                    yaxis_title="",

                    plot_bgcolor="white",
                    paper_bgcolor="white",

                    height=390,

                    showlegend=False,

                    margin=dict(
                        l=35,
                        r=100,
                        t=90,
                        b=55
                    ),

                    xaxis=dict(
                        showgrid=True,
                        gridcolor="#E8EDF2",
                        zeroline=False,
                        showline=False,
                        range=[
                            0,
                            max(esg_chart_df["Số câu"].max() * 1.25, 1)
                        ]
                    ),

                    yaxis=dict(
                        showgrid=False,
                        showline=False,
                        tickfont=dict(
                            size=13,
                            color="#334155"
                        )
                    ),

                    font=dict(
                        family="Arial",
                        size=12,
                        color="#334155"
                    ),

                    bargap=0.35
                )

                st.plotly_chart(
                    fig_esg,
                    use_container_width=True
                )

                st.caption(
                    f"Tổng số câu được phân loại: {total_sentences:,.0f} câu."
                )

            # ------------------------------------------------
            # SUBTOPIC RESULTS
            # ------------------------------------------------

            st.divider()
            st.subheader("7. Kết quả phân loại chủ đề ESG")

            if "subtopic_label" in ai_result.columns:

                topic_result = ai_result[
                    ai_result["subtopic_label"].notna()
                ].copy()

                if not topic_result.empty:

                    topic_counts = (
                        topic_result["subtopic_label"]
                        .value_counts()
                        .rename_axis("Chủ đề ESG")
                        .reset_index(name="Số câu")
                    )

                    fig_topic = px.bar(
                        topic_counts.sort_values("Số câu"),
                        x="Số câu",
                        y="Chủ đề ESG",
                        orientation="h",
                        title="Số lượng câu theo chủ đề ESG"
                    )

                    st.plotly_chart(
                        fig_topic,
                        use_container_width=True
                    )

                    st.dataframe(
                        topic_counts,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.warning(
                        "Không có câu E/S/G để phân loại chủ đề."
                    )

            # ------------------------------------------------
            # DETAILED PREDICTIONS
            # ------------------------------------------------

            st.divider()
            st.subheader("8. Chi tiết dự đoán của hai model")

            display_columns = [
                "company",
                "file_name",
                "page",
                "sentence_id",
                "sentence",
                "ESG_label",
                "ESG_confidence",
                "subtopic_label",
                "subtopic_confidence"
            ]

            display_columns = [
                col for col in display_columns
                if col in ai_result.columns
            ]

            st.dataframe(
                ai_result[display_columns],
                use_container_width=True,
                hide_index=True
            )

            # ------------------------------------------------
            # FILTER PREDICTIONS
            # ------------------------------------------------

            st.divider()
            st.subheader("9. Tra cứu câu bằng chứng")

            if "subtopic_label" in ai_result.columns:

                available_topics = sorted(
                    ai_result["subtopic_label"]
                    .dropna()
                    .unique()
                    .tolist()
                )

                if available_topics:

                    selected_topic = st.selectbox(
                        "Chọn chủ đề ESG cần tra cứu",
                        available_topics
                    )

                    evidence_df = ai_result[
                        ai_result["subtopic_label"] == selected_topic
                    ].copy()

                    st.write(
                        f"Tìm thấy **{len(evidence_df):,} câu** "
                        f"thuộc chủ đề {selected_topic}."
                    )

                    evidence_columns = [
                        "page",
                        "sentence",
                        "ESG_label",
                        "ESG_confidence",
                        "subtopic_confidence"
                    ]

                    evidence_columns = [
                        c for c in evidence_columns
                        if c in evidence_df.columns
                    ]

                    st.dataframe(
                        evidence_df[evidence_columns],
                        use_container_width=True,
                        hide_index=True
                    )

            # ----------------------------------------------------
            # XAI - EXPLAINABLE AI
            # ----------------------------------------------------

            st.divider()

            st.subheader("10. Giải thích mô hình bằng Explainable AI (SHAP)")

            st.markdown(
                """
                Chọn một câu trong báo cáo để phân tích mức độ đóng góp
                của các từ vào kết quả dự đoán của hai mô hình PhoBERT.
                """
            )

            models = get_esg_models()

            # ==========================================
            # TAB 1 - MODEL 1
            # ==========================================

            tab1, tab2 = st.tabs([
                "Model 1 - ESG Classification",
                "Model 2 - ESG Subtopic"
            ])

            # ==========================================
            # MODEL 1
            # ==========================================

            with tab1:

                st.markdown("### Giải thích phân loại E/S/G/OTHER")

                model1_candidates = ai_result[
                    ai_result["ESG_label"].notna()
                ].copy().reset_index(drop=True)

                if not model1_candidates.empty:

                    def format_model1_option(i):

                        row = model1_candidates.iloc[i]

                        sentence = str(row["sentence"])

                        page = row.get("page", "N/A")

                        return (
                            f"Trang {page} | "
                            f"{row['ESG_label']} | "
                            f"{sentence[:100]}"
                        )

                    selected_m1 = st.selectbox(
                        "Chọn câu cần giải thích:",
                        options=list(range(len(model1_candidates))),
                        format_func=format_model1_option,
                        key="xai_model1_sentence"
                    )

                    row_m1 = model1_candidates.iloc[selected_m1]

                    st.markdown("**Thông tin câu được chọn**")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Trang PDF",
                        str(row_m1.get("page", "N/A"))
                    )

                    c2.metric(
                        "Nhãn dự đoán",
                        str(row_m1["ESG_label"])
                    )

                    c3.metric(
                        "Confidence",
                        f"{float(row_m1['ESG_confidence']) * 100:.2f}%"
                    )

                    if st.button(
                        "🔍 Giải thích Model 1 bằng SHAP",
                        key="run_xai_model1",
                        type="primary"
                    ):

                        try:

                            render_shap_explanation(
                                sentence=str(row_m1["sentence"]),
                                tokenizer=models["tokenizer1"],
                                model=models["model1"],
                                predicted_label=str(row_m1["ESG_label"]),
                                id2label=MODEL1_ID2LABEL,
                                confidence=float(row_m1["ESG_confidence"]),
                                model_name="Model 1 - ESG Classification"
                            )

                        except Exception as e:

                            st.error(
                                f"Không thể giải thích Model 1: {e}"
                            )

                else:

                    st.warning(
                        "Không có câu phù hợp để giải thích Model 1."
                    )


            # ==========================================
            # MODEL 2
            # ==========================================

            with tab2:

                st.markdown("### Giải thích phân loại 11 chủ đề ESG")

                model2_candidates = ai_result[
                    ai_result["subtopic_label"].notna()
                ].copy().reset_index(drop=True)

                if not model2_candidates.empty:

                    def format_model2_option(i):

                        row = model2_candidates.iloc[i]

                        sentence = str(row["sentence"])

                        page = row.get("page", "N/A")

                        return (
                            f"Trang {page} | "
                            f"{row['subtopic_label']} | "
                            f"{sentence[:100]}"
                        )

                    selected_m2 = st.selectbox(
                        "Chọn câu cần giải thích:",
                        options=list(range(len(model2_candidates))),
                        format_func=format_model2_option,
                        key="xai_model2_sentence"
                    )

                    row_m2 = model2_candidates.iloc[selected_m2]

                    st.markdown("**Thông tin câu được chọn**")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Trang PDF",
                        str(row_m2.get("page", "N/A"))
                    )

                    c2.metric(
                        "Chủ đề dự đoán",
                        str(row_m2["subtopic_label"])
                    )

                    c3.metric(
                        "Confidence",
                        f"{float(row_m2['subtopic_confidence']) * 100:.2f}%"
                    )

                    if st.button(
                        "🔍 Giải thích Model 2 bằng SHAP",
                        key="run_xai_model2",
                        type="primary"
                    ):

                        try:

                            render_shap_explanation(
                                sentence=str(row_m2["sentence"]),
                                tokenizer=models["tokenizer2"],
                                model=models["model2"],
                                predicted_label=str(row_m2["subtopic_label"]),
                                id2label=models["id2label_model2"],
                                confidence=float(row_m2["subtopic_confidence"]),
                                model_name="Model 2 - ESG Subtopic Classification"
                            )

                        except Exception as e:

                            st.error(
                                f"Không thể giải thích Model 2: {e}"
                            )

                else:

                    st.warning(
                        "Không có câu E/S/G được phân loại chủ đề "
                        "để giải thích Model 2."
                    )
            # ------------------------------------------------
            # DOWNLOAD AI RESULTS
            # ------------------------------------------------

            st.divider()

            csv_data = ai_result.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                "⬇️ Tải kết quả phân loại CSV",
                data=csv_data,
                file_name="ESG_AI_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

            # ------------------------------------------------
            # 4.7 ESG SCORING
            # ------------------------------------------------

            st.divider()
            st.subheader("11. Chấm điểm công bố ESG")

            if st.button(
                "Tính điểm ESG",
                type="primary",
                use_container_width=True,
                key="run_esg_scoring"
            ):

                try:
                    with st.spinner("Đang tính điểm ESG..."):

                        summary_df, detail_df, score_evidence_df = (
                            calculate_esg_scores(ai_result)
                        )

                        st.session_state["score_summary"] = summary_df
                        st.session_state["score_detail"] = detail_df
                        st.session_state["score_evidence"] = score_evidence_df

                    st.success("Đã hoàn thành chấm điểm!")

                except Exception as e:
                    st.error(f"Lỗi khi chấm điểm: {e}")

            # ------------------------------------------------
            # 4.8 DISPLAY SCORING RESULTS
            # ------------------------------------------------

            if "score_summary" in st.session_state:

                summary_df = st.session_state["score_summary"]
                detail_df = st.session_state["score_detail"]
                score_evidence_df = st.session_state["score_evidence"]

                if not summary_df.empty:

                    result = summary_df.iloc[0]

                    st.markdown("### Kết quả đánh giá tổng thể")

                    c1, c2, c3, c4 = st.columns(4)

                    c1.metric(
                        "Điểm E",
                        f"{result['E_score']:.2f}/100"
                    )

                    c2.metric(
                        "Điểm S",
                        f"{result['S_score']:.2f}/100"
                    )

                    c3.metric(
                        "Điểm G",
                        f"{result['G_score']:.2f}/100"
                    )

                    c4.metric(
                        "Điểm ESG",
                        f"{result['ESG_score']:.2f}/100"
                    )

                    st.markdown("### Chi tiết điểm 12 chủ đề")

                    display_detail = detail_df[
                        [
                            "topic",
                            "pillar",
                            "evidence_count",
                            "score_0_3",
                            "evidence_pages",
                            "review_flag"
                        ]
                    ].rename(
                        columns={
                            "topic": "Chủ đề ESG",
                            "pillar": "Trụ cột",
                            "evidence_count": "Số câu bằng chứng",
                            "score_0_3": "Điểm chủ đề",
                            "evidence_pages": "Trang bằng chứng",
                            "review_flag": "Trạng thái kiểm tra"
                        }
                    )

                    st.dataframe(
                        display_detail,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.markdown("### Tra cứu câu bằng chứng")

                    if not score_evidence_df.empty:

                        topic_options = sorted(
                            score_evidence_df["topic"]
                            .dropna()
                            .unique()
                        )

                        selected_score_topic = st.selectbox(
                            "Chọn chủ đề ESG",
                            topic_options,
                            key="score_topic_filter"
                        )

                        selected_evidence = score_evidence_df[
                            score_evidence_df["topic"]
                            == selected_score_topic
                        ].copy()


                        selected_evidence["sentence_score"] = pd.to_numeric(
                            selected_evidence["sentence_score"],
                            errors="coerce"
                        )

                        selected_evidence.loc[
                            selected_evidence["sentence_score"] == 1,
                            "sentence_reason"
                        ] = "Có tín hiệu chính sách/hoạt động định tính"
                        selected_evidence = selected_evidence.rename(
                            columns={
                                "page": "Trang PDF",
                                "sentence": "Câu bằng chứng",
                                "sentence_score": "Điểm câu",
                                "sentence_reason": "Lý do chấm điểm"
                            }
                        )

                        st.dataframe(
                            selected_evidence[
                                [
                                    "Trang PDF",
                                    "Câu bằng chứng",
                                    "Điểm câu",
                                    "Lý do chấm điểm"
                                ]
                            ],
                            use_container_width=True,
                            hide_index=True
                        )

                    else:
                        st.info(
                            "Không tìm thấy câu bằng chứng để chấm điểm."
                        )

                    # Download scoring results
                    st.markdown("### Tải kết quả chấm điểm")

                    score_csv = detail_df.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        "Tải kết quả điểm ESG CSV",
                        data=score_csv,
                        file_name="ESG_scoring_results.csv",
                        mime="text/csv"
                    )
