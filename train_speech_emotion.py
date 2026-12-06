"""
Speech Emotion Recognition (SER) Training Script
Trains on RAVDESS (Speech + Song, 2,452 clips) and TESS (2,800 clips) from Downloads,
evaluates speaker-independent RAVDESS & combined held-out accuracy/F1/confusion matrix,
and saves the production model to models/speech_emotion_model.joblib.
"""

import io
import json
import logging
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import CANONICAL_EMOTIONS
from modules.ser_features import extract_ser_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PsychStateAI.TrainSER")

BASE_DIR = Path(__file__).resolve().parent
DL_DIR = Path(os.path.expanduser("~/Downloads"))
MODELS_DIR = BASE_DIR / "models"
BENCHMARK_DIR = BASE_DIR / "data" / "benchmark"

RAVDESS_EMO_MAP = {
    "01": "neutral",
    "02": "neutral",  # calm merged with neutral for 7-class Ekman taxonomy
    "03": "joy",
    "04": "sadness",
    "05": "anger",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

TESS_EMO_MAP = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "joy",
    "neutral": "neutral",
    "ps": "surprise",
    "sad": "sadness",
}


def _extract_from_zip(args: Tuple[str, List[str]]):
    zip_path_str, names = args
    rows = []
    with zipfile.ZipFile(zip_path_str, "r") as zf:
        for name in names:
            stem = Path(name).stem
            parts = stem.split("-")
            if len(parts) != 7:
                continue
            emo = RAVDESS_EMO_MAP.get(parts[2])
            if emo is None:
                continue
            actor = int(parts[6])
            raw = zf.read(name)
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            vec = extract_ser_features(audio, sr=sr)
            rows.append((vec, emo, f"RAVDESS_Actor_{actor:02d}", "RAVDESS", actor))
    return rows


def _extract_tess_batch(paths: List[str]):
    rows = []
    for p_str in paths:
        p = Path(p_str)
        parts = p.stem.lower().split("_")
        if len(parts) < 3:
            continue
        emo = TESS_EMO_MAP.get(parts[-1])
        if emo is None:
            continue
        speaker = parts[0].upper()
        audio, sr = sf.read(str(p), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        vec = extract_ser_features(audio, sr=sr)
        rows.append((vec, emo, f"TESS_{speaker}", "TESS", 0))
    return rows


def load_all_ser_features():
    all_rows = []
    tasks_zip = []
    for zname in ["Audio_Speech_Actors_01-24.zip", "Audio_Song_Actors_01-24.zip"]:
        zp = DL_DIR / zname
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            wavs = [n for n in zf.namelist() if n.endswith(".wav")]
        chunk = max(1, len(wavs) // 6)
        for i in range(0, len(wavs), chunk):
            tasks_zip.append((str(zp), wavs[i : i + chunk]))

    tess_dir = DL_DIR / "doi-10.5683-sp2-e8h2mf"
    tess_wavs = [str(p) for p in tess_dir.rglob("*.wav")] if tess_dir.exists() else []
    tasks_tess = []
    if tess_wavs:
        chunk = max(1, len(tess_wavs) // 6)
        for i in range(0, len(tess_wavs), chunk):
            tasks_tess.append(tess_wavs[i : i + chunk])

    logger.info("Extracting features from %d RAVDESS batches and %d TESS batches...", len(tasks_zip), len(tasks_tess))
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_extract_from_zip, t) for t in tasks_zip] + [pool.submit(_extract_tess_batch, t) for t in tasks_tess]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    X = np.vstack([r[0] for r in all_rows])
    y = np.array([r[1] for r in all_rows])
    speakers = np.array([r[2] for r in all_rows])
    sources = np.array([r[3] for r in all_rows])
    actors = np.array([r[4] for r in all_rows])
    logger.info("Extracted SER dataset: X=%s, sources=%s", X.shape, pd.Series(sources).value_counts().to_dict())
    return X, y, speakers, sources, actors


def _build_ser_ensemble() -> Pipeline:
    svc = SVC(C=8.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=42)
    mlp = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=0.05, max_iter=500, early_stopping=True, random_state=42)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", VotingClassifier([("svc", svc), ("mlp", mlp)], voting="soft", weights=[0.55, 0.45])),
    ])


def main():
    X, y, speakers, sources, actors = load_all_ser_features()

    # 1. Strict Speaker-Independent RAVDESS Evaluation (Actors 21-24 held out)
    rav_mask = sources == "RAVDESS"
    rav_tr = rav_mask & (actors <= 20)
    rav_te = rav_mask & (actors >= 21)

    m_rav = _build_ser_ensemble()
    m_rav.fit(X[rav_tr], y[rav_tr])
    p_rav = m_rav.predict(X[rav_te])
    rav_acc = float(accuracy_score(y[rav_te], p_rav))
    rav_p, rav_r, rav_f1, _ = precision_recall_fscore_support(y[rav_te], p_rav, average="macro", zero_division=0)
    logger.info("RAVDESS Speaker-Independent Test (Actors 21-24, N=%d) -> Acc=%.4f MacroF1=%.4f", np.sum(rav_te), rav_acc, rav_f1)

    # 2. Combined RAVDESS + TESS Evaluation (80/20 stratified split)
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx, test_size=0.20, stratify=y, random_state=42)
    m_comb = _build_ser_ensemble()
    m_comb.fit(X[tr_idx], y[tr_idx])
    p_comb = m_comb.predict(X[te_idx])
    comb_acc = float(accuracy_score(y[te_idx], p_comb))
    comb_p, comb_r, comb_f1, _ = precision_recall_fscore_support(y[te_idx], p_comb, average="macro", zero_division=0)
    _, _, comb_wf1, _ = precision_recall_fscore_support(y[te_idx], p_comb, average="weighted", zero_division=0)
    cm = confusion_matrix(y[te_idx], p_comb, labels=CANONICAL_EMOTIONS).tolist()
    logger.info("Combined RAVDESS+TESS Test (N=%d) -> Acc=%.4f MacroF1=%.4f WeightedF1=%.4f", len(te_idx), comb_acc, comb_f1, comb_wf1)

    # 3. Fit Production Model on 100% of RAVDESS + TESS
    prod_model = _build_ser_ensemble()
    prod_model.fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(prod_model, MODELS_DIR / "speech_emotion_model.joblib")

    report = {
        "n_total": int(len(y)),
        "ravdess_count": int(np.sum(sources == "RAVDESS")),
        "tess_count": int(np.sum(sources == "TESS")),
        "classes": CANONICAL_EMOTIONS,
        "ravdess_speaker_independent": {
            "n_train": int(np.sum(rav_tr)),
            "n_test": int(np.sum(rav_te)),
            "accuracy": rav_acc,
            "macro_precision": float(rav_p),
            "macro_recall": float(rav_r),
            "macro_f1": float(rav_f1),
        },
        "combined_test": {
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "accuracy": comb_acc,
            "macro_precision": float(comb_p),
            "macro_recall": float(comb_r),
            "macro_f1": float(comb_f1),
            "weighted_f1": float(comb_wf1),
            "confusion_matrix": cm,
        },
    }
    with open(BENCHMARK_DIR / "speech_emotion_report.json", "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved models/speech_emotion_model.joblib and data/benchmark/speech_emotion_report.json")


if __name__ == "__main__":
    main()
