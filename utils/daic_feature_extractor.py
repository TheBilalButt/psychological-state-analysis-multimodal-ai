"""
DAIC-WOZ Multimodal Feature Extractor & Dataset Processor
Psychological State Analysis Using Multimodal AI - COMSATS University Wah

Processes genuine clinical multimodal data from USC ICT DAIC-WOZ:
1. Text Modality (TRANSCRIPT.csv):
   - Participant-only utterances
   - Pennebaker LIWC biomarkers: 1st-person singular pronouns (I/me/my), absolutist words
   - Sentiment polarity (+ve, -ve, neutral)
2. Acoustic Modality (COVAREP.csv & AUDIO.wav):
   - Vocal tone & dynamics: Fundamental Frequency F0 mean and SD (pitch flattening)
   - Loudness / energy dynamics, Peak slope (glottal tension), NAQ (breathiness)
   - Monotone vs normal vocal prosody contrast
3. Visual Modality (CLNF_pose.txt & CLNF_AUs.txt):
   - Head Pose Tilt: Pitch (Rx - downward head droop), Yaw (Ry - lateral turn), Roll (Rz)
   - Facial Action Units: AU01 (inner brow), AU04 (brow lowerer), AU12 (smile), AU15 (lip depressor)
"""

import os
import re
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger("PsychStateAI.DAICFeatureExtractor")

FIRST_PERSON_PRONOUNS = {"i", "me", "my", "myself", "mine"}
ABSOLUTIST_WORDS = {
    "always", "never", "completely", "totally", "entirely", "constantly",
    "definitely", "absolutely", "everything", "nothing", "all", "none", "must"
}
NEGATIVE_VALENCE_WORDS = {
    "sad", "depressed", "hopeless", "worthless", "tired", "exhausted", "pain",
    "hurt", "lonely", "alone", "fail", "failure", "crying", "miserable",
    "struggle", "anxious", "scared", "fear", "dread", "bad", "terrible", "awful"
}
POSITIVE_VALENCE_WORDS = {
    "happy", "good", "great", "smile", "love", "enjoy", "fun", "blessed",
    "grateful", "excited", "wonderful", "peaceful", "proud", "satisfied", "content"
}


def extract_participant_text_features(transcript_path: Path) -> Dict[str, float]:
    """Extracts linguistic, Pennebaker LIWC, and sentiment features from transcript."""
    if not transcript_path.exists():
        return {}

    try:
        df = pd.read_csv(transcript_path, sep="\t")
    except Exception:
        try:
            df = pd.read_csv(transcript_path)
        except Exception:
            return {}

    if "speaker" not in df.columns or "value" not in df.columns:
        return {}

    # Isolate Participant speech
    p_df = df[df["speaker"].astype(str).str.lower().str.contains("participant")].copy()
    all_text = " ".join(p_df["value"].dropna().astype(str).tolist()).lower()

    words = re.findall(r"\b[a-z'-]+\b", all_text)
    total_words = max(len(words), 1)

    # LIWC counts
    fps_count = sum(1 for w in words if w in FIRST_PERSON_PRONOUNS)
    abs_count = sum(1 for w in words if w in ABSOLUTIST_WORDS)
    neg_count = sum(1 for w in words if w in NEGATIVE_VALENCE_WORDS)
    pos_count = sum(1 for w in words if w in POSITIVE_VALENCE_WORDS)

    fps_ratio = (fps_count / total_words) * 100.0
    abs_ratio = (abs_count / total_words) * 100.0
    neg_ratio = (neg_count / total_words) * 100.0
    pos_ratio = (pos_count / total_words) * 100.0

    # Net sentiment polarity: -1.0 to +1.0
    sentiment_polarity = (pos_count - neg_count) / max((pos_count + neg_count), 1)

    return {
        "text_total_words": float(total_words),
        "text_fps_ratio": round(fps_ratio, 3),
        "text_abs_ratio": round(abs_ratio, 3),
        "text_neg_ratio": round(neg_ratio, 3),
        "text_pos_ratio": round(pos_ratio, 3),
        "text_sentiment_polarity": round(float(sentiment_polarity), 3)
    }


def extract_participant_audio_features(covarep_path: Path) -> Dict[str, float]:
    """Extracts acoustic biomarkers from COVAREP features."""
    if not covarep_path.exists():
        return {}

    try:
        df = pd.read_csv(covarep_path, header=None)
        # In COVAREP standard:
        # Col 0: F0 (Fundamental frequency pitch)
        # Col 1: VUV (Voiced/Unvoiced flag: 1 = voiced, 0 = unvoiced)
        # Col 2: NAQ (Normalized Amplitude Quotient)
        # Col 3: QOQ (Quasi-Open Quotient)
        # Col 4: H1H2
        # Col 7: PeakSlope
        f0 = df[0].values
        vuv = df[1].values
        naq = df[2].values
        peak_slope = df[7].values

        voiced_mask = (vuv == 1) & (f0 > 50) & (f0 < 500)
        valid_f0 = f0[voiced_mask]

        if len(valid_f0) > 0:
            f0_mean = float(np.mean(valid_f0))
            f0_std = float(np.std(valid_f0))  # Vocal pitch variability (monotone indicator)
        else:
            f0_mean, f0_std = 0.0, 0.0

        valid_naq = naq[voiced_mask & ~np.isnan(naq)]
        naq_mean = float(np.mean(valid_naq)) if len(valid_naq) > 0 else 0.0

        valid_ps = peak_slope[voiced_mask & ~np.isnan(peak_slope)]
        peak_slope_mean = float(np.mean(valid_ps)) if len(valid_ps) > 0 else 0.0

        voiced_ratio = float(np.sum(voiced_mask) / max(len(vuv), 1))

        return {
            "audio_f0_mean": round(f0_mean, 2),
            "audio_f0_std": round(f0_std, 2),
            "audio_naq_mean": round(naq_mean, 4),
            "audio_peak_slope": round(peak_slope_mean, 4),
            "audio_voiced_ratio": round(voiced_ratio, 3)
        }
    except Exception as e:
        logger.warning("Error reading COVAREP features: %s", e)
        return {}


def extract_participant_visual_features(pose_path: Path, aus_path: Path) -> Dict[str, float]:
    """Extracts visual Action Units and 3D Head Pose Tilt (Pitch, Yaw, Roll)."""
    feats = {}
    # Head Pose Tilt
    if pose_path.exists():
        try:
            df_pose = pd.read_csv(pose_path)
            df_pose.columns = [c.strip() for c in df_pose.columns]
            if "confidence" in df_pose.columns:
                valid_pose = df_pose[df_pose["confidence"] > 0.6]
            else:
                valid_pose = df_pose

            if not valid_pose.empty:
                # Rx is Pitch (tilt up/down in radians)
                rx_deg = np.degrees(valid_pose["Rx"].values)
                # Ry is Yaw (turning left/right in radians)
                ry_deg = np.degrees(valid_pose["Ry"].values)
                # Rz is Roll (tilt side-to-side in radians)
                rz_deg = np.degrees(valid_pose["Rz"].values)

                feats["visual_pitch_mean"] = round(float(np.mean(rx_deg)), 2)
                feats["visual_pitch_std"] = round(float(np.std(rx_deg)), 2)
                feats["visual_yaw_mean"] = round(float(np.mean(ry_deg)), 2)
                feats["visual_roll_mean"] = round(float(np.mean(rz_deg)), 2)
        except Exception as e:
            logger.warning("Error parsing head pose: %s", e)

    # Action Units
    if aus_path.exists():
        try:
            df_aus = pd.read_csv(aus_path)
            df_aus.columns = [c.strip() for c in df_aus.columns]
            # AU12 is smile (Lip corner puller)
            # AU04 is brow lowerer (frown/sadness)
            # AU01 is inner brow raiser
            # AU15 is lip corner depressor
            for au_name in ["AU01_r", "AU04_r", "AU12_r", "AU15_r", "AU01_c", "AU04_c", "AU12_c", "AU15_c"]:
                if au_name in df_aus.columns:
                    feats[f"visual_{au_name}"] = round(float(df_aus[au_name].mean()), 4)
        except Exception as e:
            logger.warning("Error parsing Action Units: %s", e)

    return feats


def process_participant_directory(participant_id: int, base_dir: Path) -> Dict[str, Any]:
    """Combines text, audio, and vision modalities for a single DAIC participant."""
    pid = int(participant_id)
    transcript_file = base_dir / f"{pid}_TRANSCRIPT.csv"
    covarep_file = base_dir / f"{pid}_COVAREP.csv"
    pose_file = base_dir / f"{pid}_CLNF_pose.txt"
    aus_file = base_dir / f"{pid}_CLNF_AUs.txt"

    text_f = extract_participant_text_features(transcript_file)
    audio_f = extract_participant_audio_features(covarep_file)
    visual_f = extract_participant_visual_features(pose_file, aus_file)

    combined = {"participant_id": pid}
    combined.update(text_f)
    combined.update(audio_f)
    combined.update(visual_f)

    return combined
