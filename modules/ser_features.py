"""
Shared Acoustic Feature Extractor for Speech Emotion Recognition (SER)
Used by both train_speech_emotion.py (RAVDESS + TESS) and modules/speech_analysis.py.
"""

import numpy as np
import librosa

TARGET_SR = 16000


def extract_ser_features(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Extracts an 82-dimensional acoustic feature vector for Speech Emotion Recognition:
      - 20 MFCCs (mean, std) = 40
      - 13 Delta-MFCCs (mean, std) = 26
      - 6 Spectral/Energy features (RMS, ZCR, Centroid, Bandwidth, Rolloff, Flatness) (mean, std) = 12
      - F0 Pitch via YIN (mean, std, median, IQR) = 4
    """
    if sr != TARGET_SR:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    audio = audio.astype(np.float32)
    if len(audio) == 0:
        return np.zeros(82, dtype=np.float32)

    trimmed, _ = librosa.effects.trim(audio, top_db=25)
    if len(trimmed) >= int(0.25 * sr):
        audio = trimmed

    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = audio / peak

    # 1. MFCCs (20) + Delta-MFCCs (13)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20, n_fft=1024, hop_length=256)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    delta_mfcc = librosa.feature.delta(mfcc[:13]) if mfcc.shape[1] >= 9 else np.zeros((13, mfcc.shape[1]), dtype=np.float32)
    dmfcc_mean = np.mean(delta_mfcc, axis=1)
    dmfcc_std = np.std(delta_mfcc, axis=1)

    # 2. Spectral & Energy features
    rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=256)[0]
    zcr = librosa.feature.zero_crossing_rate(y=audio, frame_length=1024, hop_length=256)[0]
    cent = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=1024, hop_length=256)[0]
    bw = librosa.feature.spectral_bandwidth(y=audio, sr=sr, n_fft=1024, hop_length=256)[0]
    roll = librosa.feature.spectral_rolloff(y=audio, sr=sr, n_fft=1024, hop_length=256)[0]
    flat = librosa.feature.spectral_flatness(y=audio, n_fft=1024, hop_length=256)[0]

    spec_stats = np.array([
        np.mean(rms), np.std(rms),
        np.mean(zcr), np.std(zcr),
        np.mean(cent), np.std(cent),
        np.mean(bw), np.std(bw),
        np.mean(roll), np.std(roll),
        np.mean(flat), np.std(flat),
    ], dtype=np.float32)

    # 3. Fast Pitch (F0) via YIN
    try:
        f0 = librosa.yin(audio, fmin=65.0, fmax=500.0, sr=sr, frame_length=1024, hop_length=256)
        valid_f0 = f0[np.isfinite(f0) & (f0 > 66.0) & (f0 < 495.0)]
        if len(valid_f0) > 2:
            q75, q25 = np.percentile(valid_f0, [75, 25])
            f0_stats = np.array([np.mean(valid_f0), np.std(valid_f0), np.median(valid_f0), q75 - q25], dtype=np.float32)
        else:
            f0_stats = np.zeros(4, dtype=np.float32)
    except Exception:
        f0_stats = np.zeros(4, dtype=np.float32)

    vec = np.concatenate([mfcc_mean, mfcc_std, dmfcc_mean, dmfcc_std, spec_stats, f0_stats]).astype(np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec
