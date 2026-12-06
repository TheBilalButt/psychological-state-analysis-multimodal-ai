"""
External Text Datasets Training & Evaluation:
1. Depression Severity Dataset (usmaann/Depression_Severity_Dataset, 4 ordinal classes: minimum/mild/moderate/severe)
2. Reddit Depression Dataset (mrjunos/depression-reddit-cleaned, binary: control vs depressed)

Saves trained models to models/ and evaluation metrics to data/benchmark/external_datasets_report.json.
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PsychStateAI.ExternalText")

BASE_DIR = Path(__file__).resolve().parent
EXT_DIR = BASE_DIR / "data" / "external_datasets"
MODELS_DIR = BASE_DIR / "models"
BENCHMARK_DIR = BASE_DIR / "data" / "benchmark"


def build_text_pipeline(C: float = 1.0) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.92, max_features=25000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4, max_df=0.92, max_features=20000, sublinear_tf=True)),
    ])
    return Pipeline([
        ("feats", feats),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=C, class_weight="balanced", random_state=42, max_iter=3000),
            cv=3,
            method="sigmoid",
        )),
    ])


def train_depression_severity():
    path = EXT_DIR / "depression_severity_reddit.csv"
    df = pd.read_csv(path).dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["label"], test_size=0.20, stratify=df["label"], random_state=42
    )

    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.92, max_features=25000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4, max_df=0.92, max_features=20000, sublinear_tf=True)),
    ])
    pipe = Pipeline([
        ("feats", feats),
        ("clf", LogisticRegression(C=1.5, class_weight="balanced", max_iter=2000, random_state=42)),
    ])
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)

    classes = ["minimum", "mild", "moderate", "severe"]
    acc = float(accuracy_score(y_te, y_pred))
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(y_te, y_pred, average="macro", zero_division=0)
    _, _, f1_w, _ = precision_recall_fscore_support(y_te, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_te, y_pred, labels=classes).tolist()

    joblib.dump(pipe, MODELS_DIR / "depression_severity_model.joblib")
    logger.info("Depression Severity (4-class) -> Acc=%.4f MacroF1=%.4f WeightedF1=%.4f", acc, f1_m, f1_w)
    return {
        "dataset": "usmaann/Depression_Severity_Dataset (Reddit 4-Class Ordinal)",
        "n_total": int(len(df)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "classes": classes,
        "accuracy": acc,
        "macro_precision": float(p_m),
        "macro_recall": float(r_m),
        "macro_f1": float(f1_m),
        "weighted_f1": float(f1_w),
        "confusion_matrix": cm,
    }


def train_reddit_depression():
    path = EXT_DIR / "reddit_depression_cleaned.csv"
    df = pd.read_csv(path).dropna(subset=["text", "labels"]).copy()
    df["text"] = df["text"].astype(str)
    df["labels"] = df["labels"].astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["labels"], test_size=0.20, stratify=df["labels"], random_state=42
    )

    pipe = build_text_pipeline(C=0.8)
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    y_prob = pipe.predict_proba(X_te)[:, 1]

    acc = float(accuracy_score(y_te, y_pred))
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(y_te, y_pred, average="macro", zero_division=0)
    _, _, f1_w, _ = precision_recall_fscore_support(y_te, y_pred, average="weighted", zero_division=0)
    auc = float(roc_auc_score(y_te, y_prob))
    cm = confusion_matrix(y_te, y_pred, labels=[0, 1]).tolist()

    joblib.dump(pipe, MODELS_DIR / "reddit_depression_model.joblib")
    logger.info("Reddit Depression (Binary) -> Acc=%.4f MacroF1=%.4f ROC-AUC=%.4f", acc, f1_m, auc)
    return {
        "dataset": "mrjunos/depression-reddit-cleaned (eRisk/Reddit Style Binary)",
        "n_total": int(len(df)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "classes": ["control", "depressed"],
        "accuracy": acc,
        "macro_precision": float(p_m),
        "macro_recall": float(r_m),
        "macro_f1": float(f1_m),
        "weighted_f1": float(f1_w),
        "roc_auc": auc,
        "confusion_matrix": cm,
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    sev_res = train_depression_severity()
    red_res = train_reddit_depression()

    report = {
        "depression_severity": sev_res,
        "reddit_depression": red_res,
        "notes": {
            "SWDD": "Sina Weibo Depression Dataset (Chinese) requires manual Google Drive / Baidu Netdisk download; documented in benchmark metadata.",
            "eRisk_RSED": "Official CLEF eRisk / RSED datasets require institutional EULA approval at erisk.irlab.org; evaluated equivalent public Reddit depression corpus (7,731 posts).",
        },
    }
    with open(BENCHMARK_DIR / "external_datasets_report.json", "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved external dataset models and report.")


if __name__ == "__main__":
    main()
