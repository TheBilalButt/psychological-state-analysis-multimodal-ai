"""
Extracts Participant-Diarized Acoustic Features ({ID}_AUDIO.wav + {ID}_TRANSCRIPT.csv)
and 3D Facial Landmark Geometric Features ({ID}_CLNF_features3D.txt),
merging them into data/daic_woz/features_cache.pkl.
"""

import gc
import logging
from pathlib import Path
from typing import Dict, Any, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PsychStateAI.ExtraDAICFeatures")

DAIC_DIR = Path(__file__).resolve().parent.parent / "data" / "daic_woz"
PARTICIPANTS_DIR = DAIC_DIR / "participants"
CACHE_PATH = DAIC_DIR / "features_cache.pkl"


def _dist3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, i: int, j: int) -> np.ndarray:
    return np.sqrt((x[:, i] - x[:, j]) ** 2 + (y[:, i] - y[:, j]) ** 2 + (z[:, i] - z[:, j]) ** 2)


def extract_diarized_wav_features(wav_path: Path, transcript_path: Path) -> Dict[str, float]:
    """Extracts Participant-only acoustic features by slicing AUDIO.wav using TRANSCRIPT timestamps."""
    feats: Dict[str, float] = {}
    if not wav_path.exists() or not transcript_path.exists():
        return feats

    try:
        try:
            t_df = pd.read_csv(transcript_path, sep="\t")
        except Exception:
            t_df = pd.read_csv(transcript_path)

        if "speaker" not in t_df.columns or "start_time" not in t_df.columns or "stop_time" not in t_df.columns:
            return feats

        p_df = t_df[t_df["speaker"].astype(str).str.lower().str.contains("participant")].copy()
        p_df["start_time"] = pd.to_numeric(p_df["start_time"], errors="coerce")
        p_df["stop_time"] = pd.to_numeric(p_df["stop_time"], errors="coerce")
        p_df = p_df.dropna(subset=["start_time", "stop_time"])
        p_df = p_df[p_df["stop_time"] > p_df["start_time"]]

        info = sf.info(str(wav_path))
        sr = info.samplerate
        total_frames = info.frames

        segments = []
        collected_frames = 0
        max_frames = int(120 * sr)  # cap at 120s of participant speech for fast, consistent stats

        with sf.SoundFile(str(wav_path)) as f:
            for _, row in p_df.iterrows():
                s_idx = max(0, int(row["start_time"] * sr))
                e_idx = min(total_frames, int(row["stop_time"] * sr))
                if e_idx <= s_idx:
                    continue
                f.seek(s_idx)
                seg = f.read(e_idx - s_idx, dtype="float32")
                if seg.ndim > 1:
                    seg = np.mean(seg, axis=1)
                segments.append(seg)
                collected_frames += len(seg)
                if collected_frames >= max_frames:
                    break

        if not segments:
            return feats

        audio = np.concatenate(segments)
        if len(audio) < sr * 0.5:
            return feats

        # Resample to 16kHz if needed
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000

        # Normalize peak lightly only to avoid near-zero underflow; keep relative RMS
        rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=512)[0]
        rms_med = float(np.median(rms)) if len(rms) else 0.0
        feats["aud_wav_rms_mean"] = float(np.mean(rms))
        feats["aud_wav_rms_std"] = float(np.std(rms))
        feats["aud_wav_rms_iqr"] = float(np.percentile(rms, 75) - np.percentile(rms, 25))
        feats["aud_wav_dyn_db"] = float(20 * np.log10((np.max(rms) + 1e-6) / (np.mean(rms) + 1e-6)))
        feats["aud_wav_silence_ratio"] = float(np.mean(rms < 0.25 * max(rms_med, 1e-6)))

        zcr = librosa.feature.zero_crossing_rate(y=audio, frame_length=1024, hop_length=512)[0]
        feats["aud_wav_zcr_mean"] = float(np.mean(zcr))
        feats["aud_wav_zcr_std"] = float(np.std(zcr))

        cent = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=512)[0]
        feats["aud_wav_cent_mean"] = float(np.mean(cent))
        feats["aud_wav_cent_std"] = float(np.std(cent))

        flat = librosa.feature.spectral_flatness(y=audio, hop_length=512)[0]
        feats["aud_wav_flat_mean"] = float(np.mean(flat))
        feats["aud_wav_flat_std"] = float(np.std(flat))

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, hop_length=512)
        for i in range(13):
            c = mfcc[i]
            feats[f"aud_wav_mfcc{i}_mean"] = float(np.mean(c))
            feats[f"aud_wav_mfcc{i}_std"] = float(np.std(c))
            feats[f"aud_wav_mfcc{i}_dstd"] = float(np.std(np.diff(c))) if len(c) > 1 else 0.0

        contrast = librosa.feature.spectral_contrast(y=audio, sr=sr, hop_length=512)
        for i in range(contrast.shape[0]):
            feats[f"aud_wav_sc{i}_mean"] = float(np.mean(contrast[i]))
            feats[f"aud_wav_sc{i}_std"] = float(np.std(contrast[i]))

    except Exception as e:
        logger.warning("WAV extract error (%s): %s", wav_path.name, e)

    return feats


def extract_3d_landmark_features(lm_path: Path) -> Dict[str, float]:
    """Extracts scale-normalized 3D facial geometry & micro-motion features."""
    feats: Dict[str, float] = {}
    if not lm_path.exists():
        return feats

    try:
        needed_pts = [21, 22, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 54, 62, 66]
        needed_names = {"confidence"} | {f"{ax}{p}" for p in needed_pts for ax in ("X", "Y", "Z")}
        df = pd.read_csv(
            lm_path,
            usecols=lambda c: c.strip() in needed_names,
            low_memory=False,
        )
        df.columns = [c.strip() for c in df.columns]
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna()
        if "confidence" in df.columns:
            df = df[df["confidence"] > 0.6]
        if len(df) < 10:
            return feats

        pt_idx = {p: idx for idx, p in enumerate(needed_pts)}
        x = np.column_stack([df[f"X{p}"].values for p in needed_pts]).astype(np.float32)
        y = np.column_stack([df[f"Y{p}"].values for p in needed_pts]).astype(np.float32)
        z = np.column_stack([df[f"Z{p}"].values for p in needed_pts]).astype(np.float32)
        del df

        def _d(i: int, j: int) -> np.ndarray:
            return _dist3d(x, y, z, pt_idx[i], pt_idx[j])

        # Inter-ocular distance for scale normalization
        iod = np.maximum(_d(36, 45), 1e-3)

        # Eye Aspect Ratio (EAR)
        ear_l = (_d(37, 41) + _d(38, 40)) / (2.0 * np.maximum(_d(36, 39), 1e-3))
        ear_r = (_d(43, 47) + _d(44, 46)) / (2.0 * np.maximum(_d(42, 45), 1e-3))
        ear = (ear_l + ear_r) / 2.0
        ear = ear[np.isfinite(ear)]
        if len(ear):
            feats["vis_lm_ear_mean"] = float(np.mean(ear))
            feats["vis_lm_ear_std"] = float(np.std(ear))
            feats["vis_lm_ear_low_ratio"] = float(np.mean(ear < 0.22))

        # Mouth Aspect Ratio (MAR) & Smile Width
        mouth_w = np.maximum(_d(48, 54), 1e-3)
        mouth_h = _d(62, 66)
        mar = mouth_h / mouth_w
        smile_w = mouth_w / iod
        mar = mar[np.isfinite(mar)]
        smile_w = smile_w[np.isfinite(smile_w)]
        if len(mar):
            feats["vis_lm_mar_mean"] = float(np.mean(mar))
            feats["vis_lm_mar_std"] = float(np.std(mar))
            feats["vis_lm_mar_q90"] = float(np.percentile(mar, 90))
        if len(smile_w):
            feats["vis_lm_smile_w_mean"] = float(np.mean(smile_w))
            feats["vis_lm_smile_w_std"] = float(np.std(smile_w))

        # Brow-to-eye distance (brow lowering/distress)
        brow_d = ((_d(21, 39) + _d(22, 42)) / 2.0) / iod
        brow_d = brow_d[np.isfinite(brow_d)]
        if len(brow_d):
            feats["vis_lm_brow_dist_mean"] = float(np.mean(brow_d))
            feats["vis_lm_brow_dist_std"] = float(np.std(brow_d))

        # Facial micro-motion velocity (normalized by IOD)
        dx = np.diff(x, axis=0)
        dy = np.diff(y, axis=0)
        dz = np.diff(z, axis=0)
        vel = np.mean(np.sqrt(dx ** 2 + dy ** 2 + dz ** 2), axis=1) / iod[1:]
        vel = vel[np.isfinite(vel)]
        if len(vel):
            feats["vis_lm_motion_mean"] = float(np.mean(vel))
            feats["vis_lm_motion_std"] = float(np.std(vel))

    except Exception as e:
        logger.warning("3D landmark error (%s): %s", lm_path.name, e)

    return feats


def _worker(pid: int) -> Dict[str, Any]:
    row: Dict[str, Any] = {"Participant_ID": int(pid)}
    row.update(extract_diarized_wav_features(
        PARTICIPANTS_DIR / f"{pid}_AUDIO.wav",
        PARTICIPANTS_DIR / f"{pid}_TRANSCRIPT.csv",
    ))
    row.update(extract_3d_landmark_features(
        PARTICIPANTS_DIR / f"{pid}_CLNF_features3D.txt",
    ))
    gc.collect()
    return row


def main():
    df = pd.read_pickle(CACHE_PATH)
    pids = df["Participant_ID"].astype(int).tolist()
    logger.info("Extracting diarized WAV + 3D landmark features for %d participants...", len(pids))

    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(_worker, pid): pid for pid in pids}
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 30 == 0 or i == len(pids):
                logger.info("Processed %d/%d participants", i, len(pids))

    extra_df = pd.DataFrame(rows)
    drop_cols = [c for c in extra_df.columns if c != "Participant_ID" and c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    df = df.merge(extra_df, on="Participant_ID", how="left")
    df.to_pickle(CACHE_PATH)
    logger.info("Updated %s with %d new features (total cols=%d)", CACHE_PATH, extra_df.shape[1] - 1, df.shape[1])


if __name__ == "__main__":
    main()
