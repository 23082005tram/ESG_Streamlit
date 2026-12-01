%%writefile /content/drive/MyDrive/ESG_Streamlit/model_inference.py

import torch
import pandas as pd
import numpy as np
import os
from huggingface_hub import snapshot_download

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

MODEL_REPO_ID = os.getenv(
    "HF_MODEL_REPO_ID",
    "your_username/esg-phobert-models"
)

HF_TOKEN = os.getenv("HF_TOKEN") or None

DEVICE = torch.device("cpu")

MAX_LENGTH = 256
BATCH_SIZE = 4

MODEL1_ID2LABEL = {
    0: "E",
    1: "S",
    2: "G",
    3: "OTHER"
}


def get_model_paths():

    repo_dir = snapshot_download(
        repo_id=MODEL_REPO_ID,
        token=HF_TOKEN
    )

    model1_path = os.path.join(
        repo_dir,
        "model1"
    )

    model2_path = os.path.join(
        repo_dir,
        "model2"
    )

    if not os.path.exists(model1_path):
        raise FileNotFoundError(
            "Không tìm thấy thư mục Model 1."
        )

    if not os.path.exists(model2_path):
        raise FileNotFoundError(
            "Không tìm thấy thư mục Model 2."
        )

    return model1_path, model2_path



# ==========================================
# 2. LOAD MODEL
# ==========================================

def load_one_model(model_path):

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def load_models():

    model1_path, model2_path = get_model_paths()

    tokenizer1, model1 = load_one_model(
        model1_path
    )

    tokenizer2, model2 = load_one_model(
        model2_path
    )

    if model1.config.num_labels != 4:
        raise ValueError(
            f"Model 1 cần 4 lớp, hiện tại có "
            f"{model1.config.num_labels} lớp."
        )

    if model2.config.num_labels != 11:
        raise ValueError(
            f"Model 2 hiện được cấu hình 11 lớp, "
            f"nhưng model có {model2.config.num_labels} lớp."
        )

    id2label_model2 = {
        int(k): v
        for k, v in model2.config.id2label.items()
    }

    if len(id2label_model2) != 11:
        raise ValueError(
            "Không đọc được đầy đủ 11 nhãn của Model 2."
        )

    return {
        "tokenizer1": tokenizer1,
        "model1": model1,
        "tokenizer2": tokenizer2,
        "model2": model2,
        "id2label_model2": id2label_model2
    }


# ==========================================
# 3. PREDICTION FUNCTION
# ==========================================

def predict_batch(
    texts,
    tokenizer,
    model,
    id2label
):

    results = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch_texts = texts[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(DEVICE)
            for key, value in encoded.items()
        }

        with torch.inference_mode():

            outputs = model(**encoded)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

            confidence, predictions = torch.max(
                probabilities,
                dim=1
            )

        predictions = predictions.cpu().tolist()
        confidence = confidence.cpu().tolist()

        for pred, conf in zip(predictions, confidence):

            results.append({
                "prediction_id": int(pred),
                "prediction": id2label[int(pred)],
                "confidence": float(conf)
            })

    return results


# ==========================================
# 4. RUN TWO MODELS
# ==========================================

def analyze_sentences(df, models):

    result = df.copy()

    if "sentence" not in result.columns:
        raise ValueError(
            "DataFrame không có cột sentence."
        )

    result["sentence"] = (
        result["sentence"]
        .fillna("")
        .astype(str)
    )

    valid_mask = result["sentence"].str.strip().ne("")

    valid_texts = result.loc[
        valid_mask, "sentence"
    ].tolist()

    if len(valid_texts) == 0:
        raise ValueError("Không có câu hợp lệ để dự đoán.")

    # ======================================
    # MODEL 1: ESG CLASSIFICATION
    # ======================================

    pred1 = predict_batch(
        valid_texts,
        models["tokenizer1"],
        models["model1"],
        MODEL1_ID2LABEL
    )

    result["ESG_label"] = None
    result["ESG_confidence"] = np.nan

    result.loc[valid_mask, "ESG_label"] = [
        item["prediction"] for item in pred1
    ]

    result.loc[valid_mask, "ESG_confidence"] = [
        item["confidence"] for item in pred1
    ]

    # ======================================
    # MODEL 2: SUBTOPIC CLASSIFICATION
    # Chỉ phân loại câu E/S/G
    # ======================================

    esg_mask = (
        valid_mask
        & result["ESG_label"].isin(["E", "S", "G"])
    )

    esg_texts = result.loc[
        esg_mask, "sentence"
    ].tolist()

    result["subtopic_label"] = None
    result["subtopic_confidence"] = np.nan

    if len(esg_texts) > 0:

        pred2 = predict_batch(
            esg_texts,
            models["tokenizer2"],
            models["model2"],
            models["id2label_model2"]
        )

        result.loc[esg_mask, "subtopic_label"] = [
            item["prediction"] for item in pred2
        ]

        result.loc[esg_mask, "subtopic_confidence"] = [
            item["confidence"] for item in pred2
        ]

    return result
