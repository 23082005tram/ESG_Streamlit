
%%writefile /content/drive/MyDrive/ESG_Streamlit/xai_explainer.py

import re
import numpy as np
import pandas as pd
import torch
import shap
from html import escape
from underthesea import word_tokenize


# ============================================================
# 1. TÁCH TỪ TRONG CÂU
# ============================================================

def split_sentence_words(text):

    if not isinstance(text, str) or not text.strip():
        return []

    segmented_text = word_tokenize(
        text.strip(),
        format="text"
    )

    return segmented_text.split()


# ============================================================
# 2. DỰ ĐOÁN XÁC SUẤT KHI ẨN TỪ
# ============================================================

def predict_masked_texts(
    masks,
    words,
    tokenizer,
    model,
    target_class_id,
    device,
    max_length=256,
    batch_size=16
):
    """
    Dự đoán xác suất của một lớp cụ thể
    trên các câu được tạo bằng cách ẩn từ.
    """

    masks = np.asarray(masks)

    reconstructed_texts = []

    for mask in masks:

        selected_words = [
            word
            for word, keep in zip(words, mask)
            if keep >= 0.5
        ]

        reconstructed_texts.append(
            " ".join(selected_words)
        )

    probabilities = []

    model.eval()

    for start in range(
        0,
        len(reconstructed_texts),
        batch_size
    ):

        batch_texts = reconstructed_texts[
            start:start + batch_size
        ]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        with torch.inference_mode():

            outputs = model(**encoded)

            probs = torch.softmax(
                outputs.logits,
                dim=1
            )

            target_probs = probs[:, target_class_id]

        probabilities.extend(
            target_probs.cpu().numpy().tolist()
        )

    return np.asarray(probabilities)


# ============================================================
# 3. GIẢI THÍCH CÂU BẰNG KERNEL SHAP
# ============================================================

def explain_shap_for_text(
    text,
    tokenizer,
    model,
    target_class_id,
    max_length=256,
    batch_size=16
):
    """
    Giải thích một câu bằng Kernel SHAP.

    Đầu vào:
        text: câu cần giải thích
        tokenizer: tokenizer của model
        model: PhoBERT model
        target_class_id: ID lớp cần giải thích

    Đầu ra:
        DataFrame chứa SHAP value của từng đơn vị từ.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Câu đầu vào không hợp lệ.")

    words = split_sentence_words(text)

    if len(words) == 0:
        raise ValueError("Không tìm thấy từ để giải thích.")

    device = next(model.parameters()).device

    # Mỗi phần tử tương ứng với một từ được giữ lại hoặc ẩn đi.
    background = np.zeros((1, len(words)))

    def predict_function(mask_matrix):

        return predict_masked_texts(
            masks=mask_matrix,
            words=words,
            tokenizer=tokenizer,
            model=model,
            target_class_id=target_class_id,
            device=device,
            max_length=max_length,
            batch_size=batch_size
        )

    explainer = shap.KernelExplainer(
        predict_function,
        background
    )

    # Giải thích câu đầy đủ, tức là giữ lại toàn bộ từ.
    full_input = np.ones((1, len(words)))

    nsamples = min(
        2 ** len(words),
        max(100, 2 * len(words) + 50)
    )

    shap_values = explainer.shap_values(
        full_input,
        nsamples=nsamples
    )

    # Chuẩn hóa kết quả giữa các phiên bản SHAP.
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values).reshape(-1)

    if len(shap_values) != len(words):
        raise ValueError(
            "Số SHAP value không khớp số từ trong câu."
        )

    # Lưu SHAP theo đúng vị trí từ trong câu gốc.
    result_df = pd.DataFrame({
        "token_index": range(len(words)),
        "word": words,
        "shap_value": shap_values
    })

    result_df["abs_shap"] = (
        result_df["shap_value"].abs()
    )

    result_df["contribution"] = np.where(
        result_df["shap_value"] >= 0,
        "Ủng hộ dự đoán",
        "Làm giảm xác suất lớp"
    )

    return result_df.sort_values(
        "abs_shap",
        ascending=False
    ).reset_index(drop=True)


# ============================================================
# 4. TẠO HTML TÔ MÀU TỪ THEO SHAP VALUE
# ============================================================

def build_shap_highlight_html(text, shap_df):
    """
    Tô màu các từ trong câu theo SHAP value.

    Cam: SHAP dương.
    Teal: SHAP âm.
    Độ đậm màu tỷ lệ với trị tuyệt đối SHAP.

    Giữ nguyên thứ tự từ trong câu gốc.
    """

    words = split_sentence_words(text)

    # Ánh xạ SHAP theo vị trí từ, không theo tên từ.
    shap_mapping = {
        int(row["token_index"]): float(row["shap_value"])
        for _, row in shap_df.iterrows()
    }

    max_shap = max(
        [abs(v) for v in shap_mapping.values()] + [1e-10]
    )

    highlight_parts = []

    for i, word in enumerate(words):

        value = shap_mapping.get(i, 0.0)

        if value > 0:

            intensity = min(
                abs(value) / max_shap,
                1
            )

            background = (
                f"rgba(249, 115, 22, "
                f"{0.15 + intensity * 0.65})"
            )

        elif value < 0:

            intensity = min(
                abs(value) / max_shap,
                1
            )

            background = (
                f"rgba(56, 163, 165, "
                f"{0.15 + intensity * 0.65})"
            )

        else:
            background = "transparent"

        tooltip = f"SHAP: {value:+.6f}"

        highlight_parts.append(
            f'<span title="{escape(tooltip)}" '
            f'style="background:{background}; '
            f'padding:4px 5px; '
            f'margin:2px 1px; '
            f'border-radius:4px; '
            f'display:inline-block;">'
            f'{escape(word.replace("_", " "))}</span>'
        )

    return " ".join(highlight_parts)
