"""
Rich Multimodal Feature Extractor for USC ICT DAIC-WOZ Corpus
Psychological State Analysis Using Multimodal AI

Extracts clinically grounded, speaker-independent multimodal features:
1. Text Modality ({ID}_TRANSCRIPT.csv):
   - Participant-only concatenated text (for TF-IDF / transformer embeddings)
   - Pennebaker LIWC markers (1st-person pronouns, absolutist, negative/positive, cognitive, fillers)
   - Conversational & psychomotor dynamics (turn count, utterance duration, speech rate,
     Ellie-to-Participant response latency, lexical diversity TTR)
2. Acoustic Modality ({ID}_COVAREP.csv, {ID}_FORMANT.csv):
   - Voiced-frame filtered F0, NAQ, QOQ, H1H2, PSP, MDQ, peakSlope, Rd, creak
   - 25 Mel-Cepstral Coefficients (MCEP_0..24) & Harmonic Phase Distortion (HMPDM/HMPDD)
   - Summary stats: mean, std, median, IQR, temporal delta std (prosodic variability)
   - Formant F1-F5 statistics & vowel space dispersion
3. Visual Modality ({ID}_CLNF_AUs.txt, {ID}_CLNF_pose.txt, {ID}_CLNF_gaze.txt):
   - Confidence-filtered Action Units (14 regression + 6 classification): mean, std, q90, active ratio
   - Clinical facial ratios: smile (AU12) vs distress (AU04+AU15), blink rate (AU45)
   - 3D Head Pose (Tx, Ty, Tz, Rx, Ry, Rz): mean, std, range, frame-to-frame velocity
   - Eye Gaze vectors & head-pose gaze: mean, std, downward gaze & aversion variance
"""

import re
import logging
from pathlib import Path
from typing import Dict, Any, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

logger = logging.getLogger("PsychStateAI.DAICRichFeatures")

FIRST_PERSON_SINGULAR = {"i", "me", "my", "myself", "mine"}
FIRST_PERSON_PLURAL = {"we", "us", "our", "ours", "ourselves"}
ABSOLUTIST_WORDS = {
    "always", "never", "completely", "totally", "entirely", "constantly",
    "definitely", "absolutely", "everything", "nothing", "all", "none", "must",
    "every", "forever", "impossible"
}
NEGATIVE_VALENCE_WORDS = {
    "sad", "depressed", "depression", "hopeless", "worthless", "tired", "exhausted",
    "pain", "hurt", "lonely", "alone", "fail", "failure", "crying", "cry", "miserable",
    "struggle", "anxious", "anxiety", "scared", "fear", "dread", "bad", "terrible",
    "awful", "stress", "stressed", "angry", "upset", "hard", "difficult", "down",
    "empty", "numb", "guilty", "ashamed", "worry", "worried", "hate", "sucks", "rough"
}
POSITIVE_VALENCE_WORDS = {
    "happy", "good", "great", "smile", "love", "enjoy", "fun", "blessed",
    "grateful", "excited", "wonderful", "peaceful", "proud", "satisfied", "content",
    "awesome", "amazing", "fantastic", "glad", "better", "best", "nice", "hope", "hopeful"
}
COGNITIVE_WORDS = {
    "think", "know", "feel", "believe", "because", "understand", "realize",
    "remember", "wonder", "suppose", "consider", "thought", "reason"
}
FILLER_WORDS = {"um", "uh", "uhh", "umm", "hmm", "like", "mean", "guess", "maybe", "yeah"}
SOMATIC_SLEEP_WORDS = {
    "sleep", "sleeping", "insomnia", "awake", "nightmare", "nightmares", "tired",
    "fatigue", "exhausted", "appetite", "eat", "eating", "weight", "headache", "energy"
}

WORD_RE = re.compile(r"\b[a-z']+\b")


def _safe_stats(arr: np.ndarray, prefix: str, include_delta: bool = False) -> Dict[str, float]:
    """Computes robust summary statistics on a 1D finite-filtered array."""
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        out = {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_median": 0.0,
            f"{prefix}_iqr": 0.0,
        }
        if include_delta:
            out[f"{prefix}_dstd"] = 0.0
        return out

    q75, q25 = np.percentile(valid, [75, 25])
    out = {
        f"{prefix}_mean": float(np.mean(valid)),
        f"{prefix}_std": float(np.std(valid)),
        f"{prefix}_median": float(np.median(valid)),
        f"{prefix}_iqr": float(q75 - q25),
    }
    if include_delta:
        out[f"{prefix}_dstd"] = float(np.std(np.diff(valid))) if len(valid) > 1 else 0.0
    return out


def extract_rich_text_features(transcript_path: Path) -> Tuple[Dict[str, float], str]:
    """Extracts psycholinguistic & conversational turn-taking features + raw participant text."""
    feats: Dict[str, float] = {}
    if not transcript_path.exists():
        return feats, ""

    try:
        df = pd.read_csv(transcript_path, sep="\t")
    except Exception:
        try:
            df = pd.read_csv(transcript_path)
        except Exception:
            return feats, ""

    if "speaker" not in df.columns or "value" not in df.columns:
        return feats, ""

    df = df.dropna(subset=["speaker"]).copy()
    df["speaker_norm"] = df["speaker"].astype(str).str.strip().str.lower()
    df["value_str"] = df["value"].fillna("").astype(str).str.strip()

    p_df = df[df["speaker_norm"].str.contains("participant")].copy()
    e_df = df[df["speaker_norm"].str.contains("ellie")].copy()

    utterances = [u for u in p_df["value_str"].tolist() if u]
    raw_text = " ".join(utterances)
    all_words = WORD_RE.findall(raw_text.lower())
    n_words = max(len(all_words), 1)
    n_utts = max(len(utterances), 1)

    # Lexical & LIWC ratios (per 100 words)
    fps_cnt = sum(1 for w in all_words if w in FIRST_PERSON_SINGULAR)
    fpp_cnt = sum(1 for w in all_words if w in FIRST_PERSON_PLURAL)
    abs_cnt = sum(1 for w in all_words if w in ABSOLUTIST_WORDS)
    neg_cnt = sum(1 for w in all_words if w in NEGATIVE_VALENCE_WORDS)
    pos_cnt = sum(1 for w in all_words if w in POSITIVE_VALENCE_WORDS)
    cog_cnt = sum(1 for w in all_words if w in COGNITIVE_WORDS)
    fil_cnt = sum(1 for w in all_words if w in FILLER_WORDS)
    som_cnt = sum(1 for w in all_words if w in SOMATIC_SLEEP_WORDS)

    feats["txt_total_words"] = float(len(all_words))
    feats["txt_total_utts"] = float(len(utterances))
    feats["txt_words_per_utt"] = float(len(all_words) / n_utts)
    feats["txt_ttr"] = float(len(set(all_words)) / n_words)
    feats["txt_mean_word_len"] = float(np.mean([len(w) for w in all_words])) if all_words else 0.0
    feats["txt_fps_pct"] = (fps_cnt / n_words) * 100.0
    feats["txt_fpp_pct"] = (fpp_cnt / n_words) * 100.0
    feats["txt_fps_to_fpp"] = float(fps_cnt / max(fpp_cnt, 1))
    feats["txt_abs_pct"] = (abs_cnt / n_words) * 100.0
    feats["txt_neg_pct"] = (neg_cnt / n_words) * 100.0
    feats["txt_pos_pct"] = (pos_cnt / n_words) * 100.0
    feats["txt_cog_pct"] = (cog_cnt / n_words) * 100.0
    feats["txt_filler_pct"] = (fil_cnt / n_words) * 100.0
    feats["txt_somatic_pct"] = (som_cnt / n_words) * 100.0
    feats["txt_sentiment_pol"] = float((pos_cnt - neg_cnt) / max(pos_cnt + neg_cnt, 1))

    # Conversational timing & response latency
    if "start_time" in df.columns and "stop_time" in df.columns:
        p_dur = (pd.to_numeric(p_df["stop_time"], errors="coerce") - pd.to_numeric(p_df["start_time"], errors="coerce")).dropna()
        p_dur = p_dur[p_dur > 0]
        e_dur = (pd.to_numeric(e_df["stop_time"], errors="coerce") - pd.to_numeric(e_df["start_time"], errors="coerce")).dropna()
        e_dur = e_dur[e_dur > 0]

        total_p_sec = float(p_dur.sum()) if len(p_dur) else 0.0
        total_e_sec = float(e_dur.sum()) if len(e_dur) else 0.0
        feats["txt_p_total_sec"] = total_p_sec
        feats["txt_p_utt_dur_mean"] = float(p_dur.mean()) if len(p_dur) else 0.0
        feats["txt_p_utt_dur_std"] = float(p_dur.std()) if len(p_dur) > 1 else 0.0
        feats["txt_p_speech_rate"] = float(len(all_words) / max(total_p_sec, 1.0))
        feats["txt_p_to_e_dur_ratio"] = float(total_p_sec / max(total_e_sec, 1.0))

        # Response latency: Ellie stop_time -> next Participant start_time
        latencies = []
        df_sorted = df.sort_values("start_time").reset_index(drop=True)
        for i in range(1, len(df_sorted)):
            prev_spk = df_sorted.loc[i - 1, "speaker_norm"]
            curr_spk = df_sorted.loc[i, "speaker_norm"]
            if "ellie" in prev_spk and "participant" in curr_spk:
                gap = float(df_sorted.loc[i, "start_time"]) - float(df_sorted.loc[i - 1, "stop_time"])
                if -0.5 <= gap <= 15.0:
                    latencies.append(max(0.0, gap))
        feats["txt_resp_latency_mean"] = float(np.mean(latencies)) if latencies else 0.0
        feats["txt_resp_latency_std"] = float(np.std(latencies)) if len(latencies) > 1 else 0.0
        feats["txt_resp_latency_median"] = float(np.median(latencies)) if latencies else 0.0

    return feats, raw_text


def extract_rich_audio_features(covarep_path: Path, formant_path: Path) -> Dict[str, float]:
    """Extracts acoustic prosodic, glottal, spectral (MCEP/HMPD), and formant features."""
    feats: Dict[str, float] = {}

    if covarep_path.exists():
        try:
            arr = pd.read_csv(covarep_path, header=None).values.astype(np.float32)
            if arr.shape[0] > 0 and arr.shape[1] >= 74:
                f0 = arr[:, 0]
                vuv = arr[:, 1]
                voiced = (vuv == 1) & np.isfinite(f0) & (f0 > 50) & (f0 < 500)
                feats["aud_voiced_ratio"] = float(np.mean(voiced))
                feats["aud_creak_ratio"] = float(np.mean(arr[voiced, 10] > 0.5)) if np.any(voiced) else 0.0

                # Key glottal & prosodic indices (voiced frames only)
                key_cols = {
                    0: "f0",
                    2: "naq",
                    3: "qoq",
                    4: "h1h2",
                    5: "psp",
                    6: "mdq",
                    7: "peak_slope",
                    8: "rd",
                }
                v_arr = arr[voiced] if np.any(voiced) else arr[:1]
                for col_idx, name in key_cols.items():
                    feats.update(_safe_stats(v_arr[:, col_idx], f"aud_{name}", include_delta=True))

                # MCEP 0..24 (cols 11..35) - mean, std, dstd
                for m_idx in range(25):
                    col = v_arr[:, 11 + m_idx]
                    valid = col[np.isfinite(col)]
                    feats[f"aud_mcep{m_idx}_mean"] = float(np.mean(valid)) if len(valid) else 0.0
                    feats[f"aud_mcep{m_idx}_std"] = float(np.std(valid)) if len(valid) else 0.0

                # HMPDM 0..12 & HMPDD 0..12 summary (cols 36..48, 61..73)
                for h_idx in range(13):
                    col_m = v_arr[:, 36 + h_idx]
                    valid_m = col_m[np.isfinite(col_m)]
                    feats[f"aud_hmpdm{h_idx}_mean"] = float(np.mean(valid_m)) if len(valid_m) else 0.0
                    col_d = v_arr[:, 61 + h_idx]
                    valid_d = col_d[np.isfinite(col_d)]
                    feats[f"aud_hmpdd{h_idx}_mean"] = float(np.mean(valid_d)) if len(valid_d) else 0.0
        except Exception as e:
            logger.warning("COVAREP parse error (%s): %s", covarep_path.name, e)

    if formant_path.exists():
        try:
            f_arr = pd.read_csv(formant_path, header=None).values.astype(np.float32)
            if f_arr.shape[0] > 0 and f_arr.shape[1] >= 3:
                for i in range(min(5, f_arr.shape[1])):
                    col = f_arr[:, i]
                    col = col[(col > 50) & (col < 5500)]
                    feats.update(_safe_stats(col, f"aud_fmt{i+1}", include_delta=False))
                # Vowel space proxy: F2/F1 dispersion
                f1 = f_arr[:, 0]
                f2 = f_arr[:, 1]
                mask = (f1 > 100) & (f1 < 1200) & (f2 > 500) & (f2 < 3500)
                if np.sum(mask) > 10:
                    feats["aud_vowel_disp"] = float(np.std(f1[mask]) * np.std(f2[mask]))
                else:
                    feats["aud_vowel_disp"] = 0.0
        except Exception as e:
            logger.warning("FORMANT parse error (%s): %s", formant_path.name, e)

    return feats


def extract_rich_visual_features(pose_path: Path, aus_path: Path, gaze_path: Path) -> Dict[str, float]:
    """Extracts confidence-filtered OpenFace Action Units, Head Pose dynamics, and Gaze features."""
    feats: Dict[str, float] = {}

    if pose_path.exists():
        try:
            df_p = pd.read_csv(pose_path)
            df_p.columns = [c.strip() for c in df_p.columns]
            if "confidence" in df_p.columns:
                valid = df_p[df_p["confidence"] > 0.6]
                feats["vis_pose_valid_ratio"] = float(len(valid) / max(len(df_p), 1))
            else:
                valid = df_p
                feats["vis_pose_valid_ratio"] = 1.0

            if not valid.empty:
                for col in ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]:
                    if col in valid.columns:
                        vals = valid[col].values.astype(np.float32)
                        if col.startswith("R"):
                            vals = np.degrees(vals)
                        feats.update(_safe_stats(vals, f"vis_pose_{col}", include_delta=True))
        except Exception as e:
            logger.warning("Pose parse error (%s): %s", pose_path.name, e)

    if aus_path.exists():
        try:
            df_a = pd.read_csv(aus_path)
            df_a.columns = [c.strip() for c in df_a.columns]
            if "confidence" in df_a.columns:
                valid = df_a[df_a["confidence"] > 0.6]
            else:
                valid = df_a

            if not valid.empty:
                au_r_cols = [c for c in valid.columns if c.endswith("_r")]
                au_c_cols = [c for c in valid.columns if c.endswith("_c")]
                for col in au_r_cols:
                    vals = valid[col].values.astype(np.float32)
                    v_fin = vals[np.isfinite(vals)]
                    feats[f"vis_{col}_mean"] = float(np.mean(v_fin)) if len(v_fin) else 0.0
                    feats[f"vis_{col}_std"] = float(np.std(v_fin)) if len(v_fin) else 0.0
                    feats[f"vis_{col}_q90"] = float(np.percentile(v_fin, 90)) if len(v_fin) else 0.0
                    feats[f"vis_{col}_active"] = float(np.mean(v_fin > 0.5)) if len(v_fin) else 0.0

                for col in au_c_cols:
                    vals = valid[col].values.astype(np.float32)
                    v_fin = vals[np.isfinite(vals)]
                    feats[f"vis_{col}_rate"] = float(np.mean(v_fin > 0.5)) if len(v_fin) else 0.0

                # Clinical ratio: smile (AU12) vs distress (AU04 + AU15)
                au12 = feats.get("vis_AU12_r_mean", 0.0)
                au04 = feats.get("vis_AU04_r_mean", 0.0)
                au15 = feats.get("vis_AU15_r_mean", 0.0)
                feats["vis_smile_vs_distress"] = float(au12 - (au04 + au15) / 2.0)
        except Exception as e:
            logger.warning("AUs parse error (%s): %s", aus_path.name, e)

    if gaze_path.exists():
        try:
            df_g = pd.read_csv(gaze_path)
            df_g.columns = [c.strip() for c in df_g.columns]
            if "confidence" in df_g.columns:
                valid = df_g[df_g["confidence"] > 0.6]
            else:
                valid = df_g

            if not valid.empty:
                for col in ["x_0", "y_0", "x_1", "y_1", "x_h0", "y_h0", "x_h1", "y_h1"]:
                    if col in valid.columns:
                        vals = valid[col].values.astype(np.float32)
                        v_fin = vals[np.isfinite(vals)]
                        feats[f"vis_gaze_{col}_mean"] = float(np.mean(v_fin)) if len(v_fin) else 0.0
                        feats[f"vis_gaze_{col}_std"] = float(np.std(v_fin)) if len(v_fin) else 0.0
                if "y_0" in valid.columns and "y_1" in valid.columns:
                    y_avg = (valid["y_0"].values + valid["y_1"].values) / 2.0
                    feats["vis_gaze_downward_ratio"] = float(np.mean(y_avg > 0.15))
        except Exception as e:
            logger.warning("Gaze parse error (%s): %s", gaze_path.name, e)

    return feats


def extract_single_participant(args: Tuple[int, str]) -> Dict[str, Any]:
    """Worker-friendly extraction for one participant."""
    pid, part_dir_str = args
    part_dir = Path(part_dir_str)
    row: Dict[str, Any] = {"Participant_ID": int(pid)}

    txt_feats, raw_text = extract_rich_text_features(part_dir / f"{pid}_TRANSCRIPT.csv")
    aud_feats = extract_rich_audio_features(
        part_dir / f"{pid}_COVAREP.csv",
        part_dir / f"{pid}_FORMANT.csv",
    )
    vis_feats = extract_rich_visual_features(
        part_dir / f"{pid}_CLNF_pose.txt",
        part_dir / f"{pid}_CLNF_AUs.txt",
        part_dir / f"{pid}_CLNF_gaze.txt",
    )

    row.update(txt_feats)
    row.update(aud_feats)
    row.update(vis_feats)
    row["raw_text"] = raw_text
    return row


def build_dataset_cache(
    daic_dir: Path,
    cache_path: Path,
    max_workers: int = 4,
) -> pd.DataFrame:
    """Extracts features for all participants in train/dev/full_test splits and caches to pickle."""
    splits = [
        ("train", daic_dir / "train_split.csv", "Participant_ID", "PHQ8_Binary", "PHQ8_Score"),
        ("dev", daic_dir / "dev_split.csv", "Participant_ID", "PHQ8_Binary", "PHQ8_Score"),
        ("test", daic_dir / "full_test_split.csv", "Participant_ID", "PHQ_Binary", "PHQ_Score"),
    ]
    part_dir = daic_dir / "participants"

    meta_rows = []
    for split_name, csv_path, id_col, bin_col, score_col in splits:
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        for _, r in df.iterrows():
            pid = int(r[id_col])
            if (part_dir / f"{pid}_TRANSCRIPT.csv").exists():
                meta_rows.append({
                    "Participant_ID": pid,
                    "split": split_name,
                    "label": int(r[bin_col]),
                    "phq_score": float(r[score_col]) if pd.notna(r[score_col]) else np.nan,
                    "gender": int(r["Gender"]) if "Gender" in r and pd.notna(r["Gender"]) else -1,
                })

    meta_df = pd.DataFrame(meta_rows)
    tasks = [(int(pid), str(part_dir)) for pid in meta_df["Participant_ID"].tolist()]
    extracted = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(extract_single_participant, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            extracted.append(fut.result())

    feat_df = pd.DataFrame(extracted)
    full_df = meta_df.merge(feat_df, on="Participant_ID", how="left")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_pickle(cache_path)
    return full_df
