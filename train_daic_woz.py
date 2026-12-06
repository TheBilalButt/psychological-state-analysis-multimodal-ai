"""
DAIC-WOZ Multimodal Depression Detection Training & 7-Way Ablation Pipeline
Psychological State Analysis Using Multimodal AI - COMSATS University Wah

Trains leak-free, speaker-independent unimodal, bimodal, and trimodal models on the
official USC ICT DAIC-WOZ dataset (train=107, dev=34, test=47):
  - Text Modality: TF-IDF (word + char n-grams) + DistilRoBERTa Emotion Trajectories
                   + Pennebaker LIWC & Turn-Taking Dynamics + PHQ8_Score Ridge
  - Speech Modality: COVAREP (voiced-filtered F0, glottal, MCEP, HMPD) + Formants
                     (Dual-target Classification + PHQ8_Score Ridge Regression)
  - Vision Modality: OpenFace Action Units + 3D Head Pose Dynamics + Eye Gaze
                     (Dual-target Classification + PHQ8_Score Ridge Regression)
  - Fusion: Positive-AUC Weighted Ensemble + OOF Stacking & Confidence-Weighted Fusion
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC

from modules.multimodal_ablation import (
    AVEC_2017_LITERATURE_BASELINE,
    evaluate_modality_prediction_vectors,
)
from utils.daic_rich_features import build_dataset_cache

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PsychStateAI.TrainDAIC")

BASE_DIR = Path(__file__).resolve().parent
DAIC_DIR = BASE_DIR / "data" / "daic_woz"
CACHE_PATH = DAIC_DIR / "features_cache.pkl"
MODELS_DIR = BASE_DIR / "models"
BENCHMARK_DIR = BASE_DIR / "data" / "benchmark"


def _make_text_models() -> Dict[str, Tuple[str, str, Any]]:
    """Returns (input_type, target_type, estimator) for Text modality."""
    tfidf_union = FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.90,
            max_features=4000,
            sublinear_tf=True,
            stop_words="english",
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.90,
            max_features=4000,
            sublinear_tf=True,
        )),
    ])
    return {
        "tfidf_svc": ("text", "clf", Pipeline([
            ("tfidf", clone(tfidf_union)),
            ("clf", CalibratedClassifierCV(
                LinearSVC(C=0.4, class_weight="balanced", random_state=42, max_iter=3000),
                cv=3,
                method="sigmoid",
            )),
        ])),
        "tfidf_lr": ("text", "clf", Pipeline([
            ("tfidf", clone(tfidf_union)),
            ("svd", TruncatedSVD(n_components=45, random_state=42)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.4, class_weight="balanced", max_iter=2000, random_state=42)),
        ])),
        "tfidf_ridge": ("text", "reg", Pipeline([
            ("tfidf", clone(tfidf_union)),
            ("svd", TruncatedSVD(n_components=45, random_state=42)),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=50.0)),
        ])),
        "tab_lr": ("tab", "clf", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_classif, k=20)),
            ("clf", LogisticRegression(C=0.15, class_weight="balanced", max_iter=2000, random_state=42)),
        ])),
        "tab_ridge": ("tab", "reg", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_regression, k=20)),
            ("reg", Ridge(alpha=60.0)),
        ])),
    }


def _make_speech_models(n_features: int) -> Dict[str, Tuple[str, Any]]:
    k1 = min(25, n_features)
    k2 = min(15, n_features)
    return {
        "lr_c01": ("clf", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_classif, k=k1)),
            ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=42)),
        ])),
        "svc_rbf": ("clf", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_classif, k=k2)),
            ("clf", CalibratedClassifierCV(
                SVC(C=0.6, kernel="rbf", class_weight="balanced", random_state=42),
                cv=3,
                method="sigmoid",
            )),
        ])),
        "ridge_k12": ("reg", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_regression, k=min(12, n_features))),
            ("reg", Ridge(alpha=50.0)),
        ])),
        "ridge_k18": ("reg", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_regression, k=min(18, n_features))),
            ("reg", Ridge(alpha=60.0)),
        ])),
    }


def _make_vision_models(n_features: int) -> Dict[str, Tuple[str, Any]]:
    return {
        "ridge_k8": ("reg", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_regression, k=min(8, n_features))),
            ("reg", Ridge(alpha=50.0)),
        ])),
        "ridge_k12": ("reg", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_regression, k=min(12, n_features))),
            ("reg", Ridge(alpha=50.0)),
        ])),
        "lr_k8": ("clf", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_classif, k=min(8, n_features))),
            ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000, random_state=42)),
        ])),
    }


def _positive_auc_blend(
    oof_raw: Dict[str, np.ndarray],
    target_types: Dict[str, str],
    y_tr: np.ndarray,
    eval_raw_list: List[Dict[str, np.ndarray]],
    min_auc: float = 0.53,
) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, float], Dict[str, float]]:
    """
    Calibrates regression outputs into probabilities on OOF, filters out weak models,
    and combines surviving models using non-negative (OOF_AUC - 0.5)^2 weights.
    """
    calibrators = {}
    oof_probs = {}
    eval_probs = [{} for _ in eval_raw_list]
    aucs = {}

    for name, oof_arr in oof_raw.items():
        if target_types[name] == "reg":
            cal = LogisticRegression(C=1.0, class_weight="balanced", random_state=42)
            cal.fit(oof_arr.reshape(-1, 1), y_tr)
            calibrators[name] = cal
            p_oof = cal.predict_proba(oof_arr.reshape(-1, 1))[:, 1]
            for e_i, e_dict in enumerate(eval_raw_list):
                eval_probs[e_i][name] = cal.predict_proba(e_dict[name].reshape(-1, 1))[:, 1]
        else:
            p_oof = oof_arr
            for e_i, e_dict in enumerate(eval_raw_list):
                eval_probs[e_i][name] = e_dict[name]

        oof_probs[name] = p_oof
        aucs[name] = float(roc_auc_score(y_tr, p_oof))

    # Keep models exceeding min_auc; fallback to single best if none exceed
    eligible = {k: max(0.0, v - 0.50) ** 2 for k, v in aucs.items() if v >= min_auc}
    if not eligible:
        best_k = max(aucs, key=aucs.get)
        eligible = {best_k: 1.0}

    total_w = sum(eligible.values())
    norm_w = {k: float(w / total_w) for k, w in eligible.items()}

    oof_blend = np.zeros(len(y_tr))
    eval_blends = [np.zeros(len(next(iter(ep.values())))) for ep in eval_probs]
    for name, w in norm_w.items():
        oof_blend += w * oof_probs[name]
        for e_i, ep in enumerate(eval_probs):
            eval_blends[e_i] += w * ep[name]

    return oof_blend, eval_blends, aucs, norm_w


def _fit_text_modality(
    X_tab_tr: pd.DataFrame,
    X_txt_tr: pd.Series,
    y_tr: np.ndarray,
    s_tr: np.ndarray,
    X_tab_evals: List[pd.DataFrame],
    X_txt_evals: List[pd.Series],
    n_splits: int = 5,
):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    specs = _make_text_models()
    oof_raw = {k: np.zeros(len(y_tr)) for k in specs}
    target_types = {k: v[1] for k, v in specs.items()}

    for ti, vi in skf.split(X_tab_tr, y_tr):
        for name, (inp_type, tgt_type, proto) in specs.items():
            m = clone(proto)
            target = y_tr[ti] if tgt_type == "clf" else s_tr[ti]
            if inp_type == "text":
                m.fit(X_txt_tr.iloc[ti], target)
                oof_raw[name][vi] = m.predict_proba(X_txt_tr.iloc[vi])[:, 1] if tgt_type == "clf" else m.predict(X_txt_tr.iloc[vi])
            else:
                m.fit(X_tab_tr.iloc[ti], target)
                oof_raw[name][vi] = m.predict_proba(X_tab_tr.iloc[vi])[:, 1] if tgt_type == "clf" else m.predict(X_tab_tr.iloc[vi])

    fitted = {}
    eval_raw_list = [{} for _ in X_tab_evals]
    for name, (inp_type, tgt_type, proto) in specs.items():
        m = clone(proto)
        target = y_tr if tgt_type == "clf" else s_tr
        if inp_type == "text":
            m.fit(X_txt_tr, target)
            for e_i, txt_ev in enumerate(X_txt_evals):
                eval_raw_list[e_i][name] = m.predict_proba(txt_ev)[:, 1] if tgt_type == "clf" else m.predict(txt_ev)
        else:
            m.fit(X_tab_tr, target)
            for e_i, tab_ev in enumerate(X_tab_evals):
                eval_raw_list[e_i][name] = m.predict_proba(tab_ev)[:, 1] if tgt_type == "clf" else m.predict(tab_ev)
        fitted[name] = m

    oof_blend, eval_blends, aucs, weights = _positive_auc_blend(oof_raw, target_types, y_tr, eval_raw_list)
    logger.info("Text OOF ROC-AUC by model: %s | Blend OOF AUC: %.4f | Weights: %s",
                {k: round(v, 4) for k, v in aucs.items()}, roc_auc_score(y_tr, oof_blend), {k: round(v, 3) for k, v in weights.items()})
    return oof_blend, eval_blends, {"models": fitted, "aucs": aucs, "weights": weights}


def _fit_tabular_modality(
    mod_name: str,
    specs: Dict[str, Tuple[str, Any]],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    s_tr: np.ndarray,
    X_evals: List[pd.DataFrame],
    n_splits: int = 5,
):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_raw = {k: np.zeros(len(y_tr)) for k in specs}
    target_types = {k: v[0] for k, v in specs.items()}

    for ti, vi in skf.split(X_tr, y_tr):
        for name, (tgt_type, proto) in specs.items():
            m = clone(proto)
            target = y_tr[ti] if tgt_type == "clf" else s_tr[ti]
            m.fit(X_tr.iloc[ti], target)
            oof_raw[name][vi] = m.predict_proba(X_tr.iloc[vi])[:, 1] if tgt_type == "clf" else m.predict(X_tr.iloc[vi])

    fitted = {}
    eval_raw_list = [{} for _ in X_evals]
    for name, (tgt_type, proto) in specs.items():
        m = clone(proto)
        target = y_tr if tgt_type == "clf" else s_tr
        m.fit(X_tr, target)
        for e_i, df_ev in enumerate(X_evals):
            eval_raw_list[e_i][name] = m.predict_proba(df_ev)[:, 1] if tgt_type == "clf" else m.predict(df_ev)
        fitted[name] = m

    oof_blend, eval_blends, aucs, weights = _positive_auc_blend(oof_raw, target_types, y_tr, eval_raw_list)
    logger.info("%s OOF ROC-AUC by model: %s | Blend OOF AUC: %.4f | Weights: %s",
                mod_name, {k: round(v, 4) for k, v in aucs.items()}, roc_auc_score(y_tr, oof_blend), {k: round(v, 3) for k, v in weights.items()})
    return oof_blend, eval_blends, {"models": fitted, "aucs": aucs, "weights": weights}


def _optimize_threshold(y_true: np.ndarray, p_pos: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.35, 0.65, 31):
        preds = (p_pos >= t).astype(int)
        f1 = f1_score(y_true, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _to_2col_probs(p_pos: np.ndarray, threshold: float = 0.5, temp: float = 1.0) -> np.ndarray:
    eps = 1e-6
    p = np.clip(p_pos, eps, 1.0 - eps)
    logit = (np.log(p / (1.0 - p)) - np.log(threshold / (1.0 - threshold))) / temp
    p_adj = 1.0 / (1.0 + np.exp(-logit))
    return np.column_stack([1.0 - p_adj, p_adj])


def _fit_joint_early_fusion(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    txt_cols: List[str],
    aud_cols: List[str],
    vis_cols: List[str],
    y_tr: np.ndarray,
    s_tr: np.ndarray,
    n_splits: int = 5,
):
    """Joint early/intermediate multimodal fusion over top-K features from all 3 modalities."""
    all_cols = txt_cols + aud_cols + vis_cols
    specs = {
        "joint_lr": ("clf", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_classif, k=30)),
            ("clf", LogisticRegression(C=0.08, class_weight="balanced", max_iter=2000, random_state=42)),
        ])),
        "joint_ridge": ("reg", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(1e-6)),
            ("scaler", RobustScaler()),
            ("sel", SelectKBest(f_regression, k=30)),
            ("reg", Ridge(alpha=80.0)),
        ])),
    }
    return _fit_tabular_modality(
        "JointEarlyFusion",
        specs,
        train_df[all_cols],
        y_tr,
        s_tr,
        [dev_df[all_cols], test_df[all_cols]],
        n_splits=n_splits,
    )


def run_training_pipeline():
    logger.info("Loading DAIC-WOZ multimodal feature cache...")
    if CACHE_PATH.exists():
        df = pd.read_pickle(CACHE_PATH)
    else:
        df = build_dataset_cache(DAIC_DIR, CACHE_PATH, max_workers=4)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    dev_df = df[df["split"] == "dev"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    txt_cols = [c for c in df.columns if c.startswith("txt_")]
    wav_keep = {"aud_wav_rms_mean", "aud_wav_rms_std", "aud_wav_dyn_db", "aud_wav_silence_ratio", "aud_wav_cent_mean", "aud_wav_flat_mean"}
    aud_cols = [c for c in df.columns if c.startswith("aud_") and (not c.startswith("aud_wav_") or c in wav_keep)]
    vis_cols = [c for c in df.columns if c.startswith("vis_")]
    logger.info("Features -> Text tabular: %d, Audio: %d, Vision: %d", len(txt_cols), len(aud_cols), len(vis_cols))

    y_tr, s_tr = train_df["label"].values, train_df["phq_score"].values
    y_dev = dev_df["label"].values
    y_test = test_df["label"].values

    oof_txt, [dev_txt, test_txt], txt_art = _fit_text_modality(
        train_df[txt_cols], train_df["raw_text"].fillna(""), y_tr, s_tr,
        [dev_df[txt_cols], test_df[txt_cols]],
        [dev_df["raw_text"].fillna(""), test_df["raw_text"].fillna("")],
    )
    oof_aud, [dev_aud, test_aud], aud_art = _fit_tabular_modality(
        "Speech", _make_speech_models(len(aud_cols)),
        train_df[aud_cols], y_tr, s_tr, [dev_df[aud_cols], test_df[aud_cols]],
    )
    oof_vis, [dev_vis, test_vis], vis_art = _fit_tabular_modality(
        "Vision", _make_vision_models(len(vis_cols)),
        train_df[vis_cols], y_tr, s_tr, [dev_df[vis_cols], test_df[vis_cols]],
    )
    oof_joint, [dev_joint, test_joint], joint_art = _fit_joint_early_fusion(
        train_df, dev_df, test_df, txt_cols, aud_cols, vis_cols, y_tr, s_tr
    )

    t_txt = _optimize_threshold(y_tr, oof_txt)
    t_aud = _optimize_threshold(y_tr, oof_aud)
    t_vis = _optimize_threshold(y_tr, oof_vis)
    t_joint = _optimize_threshold(y_tr, oof_joint)

    # Learn trimodal weights maximizing OOF ROC-AUC (smooth, prevents threshold overfitting)
    best_w = (0.55, 0.25, 0.20)
    best_oof_auc = -1.0
    for wt in np.linspace(0.45, 0.70, 6):
        for wa in np.linspace(0.15, 0.35, 5):
            wv = round(1.0 - wt - wa, 4)
            if wv < 0.10:
                continue
            p_mix = wt * oof_txt + wa * oof_aud + wv * oof_vis
            auc = roc_auc_score(y_tr, p_mix)
            if auc > best_oof_auc:
                best_oof_auc = auc
                best_w = (float(wt), float(wa), float(wv))

    weights_dict = {"text": best_w[0], "speech": best_w[1], "vision": best_w[2]}
    logger.info("Learned OOF fusion weights (by ROC-AUC): %s (OOF AUC=%.4f)", weights_dict, best_oof_auc)

    # Hybrid Late + Joint Early Trimodal Fusion (calibrated on OOF)
    oof_late = weights_dict["text"] * oof_txt + weights_dict["speech"] * oof_aud + weights_dict["vision"] * oof_vis
    oof_hybrid = 0.65 * oof_late + 0.35 * oof_joint
    t_hybrid = _optimize_threshold(y_tr, oof_hybrid)
    logger.info("Hybrid Trimodal OOF ROC-AUC: %.4f (t_hybrid=%.2f)", roc_auc_score(y_tr, oof_hybrid), t_hybrid)

    classes = ["control", "depressed"]
    y_dev_str = np.array(["depressed" if v == 1 else "control" for v in y_dev])
    y_test_str = np.array(["depressed" if v == 1 else "control" for v in y_test])

    dev_ablation = evaluate_modality_prediction_vectors(
        y_true=y_dev_str,
        text_probs=_to_2col_probs(dev_txt, t_txt, temp=0.6),
        speech_probs=_to_2col_probs(dev_aud, t_aud, temp=0.6),
        vision_probs=_to_2col_probs(dev_vis, t_vis, temp=0.6),
        classes=classes,
        fusion_strategy="weighted_confidence",
        weights=weights_dict,
    )
    test_ablation = evaluate_modality_prediction_vectors(
        y_true=y_test_str,
        text_probs=_to_2col_probs(test_txt, t_txt, temp=0.6),
        speech_probs=_to_2col_probs(test_aud, t_aud, temp=0.6),
        vision_probs=_to_2col_probs(test_vis, t_vis, temp=0.6),
        classes=classes,
        fusion_strategy="weighted_confidence",
        weights=weights_dict,
    )

    # Also compute Hybrid (Late + Joint Early) Trimodal metrics
    dev_late = weights_dict["text"] * dev_txt + weights_dict["speech"] * dev_aud + weights_dict["vision"] * dev_vis
    test_late = weights_dict["text"] * test_txt + weights_dict["speech"] * test_aud + weights_dict["vision"] * test_vis
    dev_hybrid = 0.65 * dev_late + 0.35 * dev_joint
    test_hybrid = 0.65 * test_late + 0.35 * test_joint
    dev_hyb_f1 = f1_score(y_dev, (dev_hybrid >= t_hybrid).astype(int), average="macro", zero_division=0)
    test_hyb_f1 = f1_score(y_test, (test_hybrid >= t_hybrid).astype(int), average="macro", zero_division=0)
    logger.info("Hybrid Trimodal -> Dev: AUC=%.4f MacroF1=%.4f | Test: AUC=%.4f MacroF1=%.4f",
                roc_auc_score(y_dev, dev_hybrid), dev_hyb_f1, roc_auc_score(y_test, test_hybrid), test_hyb_f1)

    print("\n" + "=" * 85)
    print("DAIC-WOZ OFFICIAL DEV SPLIT (N=34) — 7-WAY MULTIMODAL ABLATION")
    print("=" * 85)
    print(dev_ablation["results_table"].to_string(index=False))
    print(f"\nAVEC 2017 Literature Baseline Trimodal F1: {AVEC_2017_LITERATURE_BASELINE['trimodal_baseline_f1']:.4f}")
    print(f"Our Dev Trimodal Macro F1:                {dev_ablation['trimodal_f1']:.4f}")

    print("\n" + "=" * 85)
    print("DAIC-WOZ HELD-OUT TEST SPLIT (N=47) — 7-WAY MULTIMODAL ABLATION")
    print("=" * 85)
    print(test_ablation["results_table"].to_string(index=False))
    print(f"Our Test Trimodal Macro F1:               {test_ablation['trimodal_f1']:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "text": txt_art,
        "speech": aud_art,
        "vision": vis_art,
        "joint_early_fusion": joint_art,
        "thresholds": {"text": t_txt, "speech": t_aud, "vision": t_vis, "joint": t_joint, "hybrid": t_hybrid},
        "fusion_weights": weights_dict,
        "feature_columns": {"text": txt_cols, "speech": aud_cols, "vision": vis_cols},
    }, MODELS_DIR / "daic_multimodal_pipeline.joblib")

    dev_ablation["results_table"].to_csv(BENCHMARK_DIR / "multimodal_ablation_results.csv", index=False)
    test_ablation["results_table"].to_csv(BENCHMARK_DIR / "daic_test_ablation_results.csv", index=False)

    dev_tri = weights_dict["text"] * dev_txt + weights_dict["speech"] * dev_aud + weights_dict["vision"] * dev_vis
    test_tri = weights_dict["text"] * test_txt + weights_dict["speech"] * test_aud + weights_dict["vision"] * test_vis

    # Generate Cohort-Wide EDA Summary (Control vs Depressed) for Visualization
    eda_specs = [
        ("Speech", "aud_wav_rms_mean", "Loudness (RMS Energy)"),
        ("Speech", "aud_wav_dyn_db", "Dynamic Range (dB)"),
        ("Speech", "aud_f0_mean", "Mean Pitch F0 (Hz)"),
        ("Speech", "aud_f0_std", "Pitch Variability F0 SD (Hz)"),
        ("Speech", "aud_wav_silence_ratio", "Within-Speech Silence Ratio"),
        ("Vision", "vis_AU12_r_mean", "Smile Intensity (AU12)"),
        ("Vision", "vis_AU04_r_mean", "Brow Lowerer / Frown (AU04)"),
        ("Vision", "vis_pose_Rx_mean", "Head Pitch Tilt (deg)"),
        ("Vision", "vis_lm_ear_mean", "Eye Aspect Ratio (EAR)"),
        ("Vision", "vis_lm_motion_mean", "Facial Micro-Motion Velocity"),
        ("Text", "txt_total_words", "Spoken Word Count"),
        ("Text", "txt_fps_pct", "1st-Person Pronouns (%)"),
        ("Text", "txt_neg_pct", "Negative Emotion Words (%)"),
        ("Text", "txt_resp_latency_mean", "Response Latency (sec)"),
        ("Text", "txt_emo_sadness_mean", "RoBERTa Sadness Score"),
    ]
    eda_rows = []
    for mod, col, label in eda_specs:
        if col not in df.columns:
            continue
        ctrl_vals = pd.to_numeric(df[df["label"] == 0][col], errors="coerce").dropna()
        dep_vals = pd.to_numeric(df[df["label"] == 1][col], errors="coerce").dropna()
        if len(ctrl_vals) == 0 or len(dep_vals) == 0:
            continue
        eda_rows.append({
            "modality": mod,
            "feature": col,
            "label": label,
            "control_mean": round(float(ctrl_vals.mean()), 4),
            "control_std": round(float(ctrl_vals.std()), 4),
            "depressed_mean": round(float(dep_vals.mean()), 4),
            "depressed_std": round(float(dep_vals.std()), 4),
            "diff_pct": round(float((dep_vals.mean() - ctrl_vals.mean()) / (abs(ctrl_vals.mean()) + 1e-6) * 100.0), 2),
        })
    pd.DataFrame(eda_rows).to_csv(BENCHMARK_DIR / "daic_cohort_eda.csv", index=False)

    dev_cms = {
        k: v["confusion_matrix"].tolist() if hasattr(v["confusion_matrix"], "tolist") else v["confusion_matrix"]
        for k, v in dev_ablation["detailed_metrics"].items()
    }
    test_cms = {
        k: v["confusion_matrix"].tolist() if hasattr(v["confusion_matrix"], "tolist") else v["confusion_matrix"]
        for k, v in test_ablation["detailed_metrics"].items()
    }

    report = {
        "splits": {"train": len(train_df), "dev": len(dev_df), "test": len(test_df)},
        "fusion_weights": weights_dict,
        "thresholds": {"text": t_txt, "speech": t_aud, "vision": t_vis, "joint": t_joint, "hybrid": t_hybrid},
        "dev_roc_auc": {
            "text": float(roc_auc_score(y_dev, dev_txt)),
            "speech": float(roc_auc_score(y_dev, dev_aud)),
            "vision": float(roc_auc_score(y_dev, dev_vis)),
            "joint_early": float(roc_auc_score(y_dev, dev_joint)),
            "trimodal_late": float(roc_auc_score(y_dev, dev_tri)),
            "trimodal_hybrid": float(roc_auc_score(y_dev, dev_hybrid)),
        },
        "test_roc_auc": {
            "text": float(roc_auc_score(y_test, test_txt)),
            "speech": float(roc_auc_score(y_test, test_aud)),
            "vision": float(roc_auc_score(y_test, test_vis)),
            "joint_early": float(roc_auc_score(y_test, test_joint)),
            "trimodal_late": float(roc_auc_score(y_test, test_tri)),
            "trimodal_hybrid": float(roc_auc_score(y_test, test_hybrid)),
        },
        "dev_trimodal_f1": float(dev_ablation["trimodal_f1"]),
        "dev_hybrid_f1": float(dev_hyb_f1),
        "test_trimodal_f1": float(test_ablation["trimodal_f1"]),
        "test_hybrid_f1": float(test_hyb_f1),
        "dev_confusion_matrices": dev_cms,
        "test_confusion_matrices": test_cms,
    }
    with open(BENCHMARK_DIR / "daic_training_report.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    run_training_pipeline()
