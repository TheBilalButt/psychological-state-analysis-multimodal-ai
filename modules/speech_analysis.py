"""
Speech Analysis Module
Psychological State Analysis Using Multimodal AI

Implements two distinct scientific analysis paths:
Path A: Speech Recognition (Whisper ASR) -> Automatic Transcription -> NLP Affect Pipeline
Path B: Vocal Feature Analysis (Librosa Acoustic Prosody: F0, RMS, Speaking Rate, Spectrogram)
"""

import time
import logging
import numpy as np
from typing import Dict, Any, Optional

from config import CANONICAL_EMOTIONS, EMOTION_VALENCE_AROUSAL
from utils.preprocessing import load_and_preprocess_audio
from utils.model_loader import load_speech_asr_pipeline
from modules.audio_features import extract_vocal_features
from modules.text_analysis import analyze_text

logger = logging.getLogger("PsychStateAI.SpeechAnalysis")

BEHAVIOR_LABELS = {
    "fear": "Fear / Anxious Arousal",
    "joy": "Joy / Expressive Positive",
    "sadness": "Sadness / Flat Monotone",
    "anger": "Anger / Agitated",
    "disgust": "Disgust / Aversive",
    "surprise": "Surprise / Alert",
    "neutral": "Neutral / Calm Steady",
}


def classify_speech_behavior(
    nlp_result: Optional[Dict[str, Any]],
    prosody_result: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Combines spoken-content emotion (Path A) and vocal-prosody affect projection (Path B)
    into a unified 7-class speech emotion & behavioral verdict.
    """
    prosody_probs = {e: 0.0 for e in CANONICAL_EMOTIONS}
    has_prosody = bool(prosody_result and prosody_result.get("success", False))
    if has_prosody:
        val = float(prosody_result.get("acoustic_valence", 0.0))
        aro = float(prosody_result.get("acoustic_arousal", 0.0))
        sigma2 = 0.45
        raw = {}
        for emo in CANONICAL_EMOTIONS:
            coords = EMOTION_VALENCE_AROUSAL[emo]
            dist2 = (val - coords["valence"]) ** 2 + (aro - coords["arousal"]) ** 2
            raw[emo] = float(np.exp(-dist2 / (2.0 * sigma2)))
        total = sum(raw.values()) or 1.0
        prosody_probs = {e: raw[e] / total for e in CANONICAL_EMOTIONS}

    has_nlp = bool(nlp_result and nlp_result.get("success", False) and nlp_result.get("emotion_probabilities"))
    if has_nlp and has_prosody:
        nlp_probs = nlp_result["emotion_probabilities"]
        combined = {
            e: round(0.60 * float(nlp_probs.get(e, 0.0)) + 0.40 * prosody_probs[e], 4)
            for e in CANONICAL_EMOTIONS
        }
        source = "Whisper Transcript + Acoustic Prosody"
    elif has_nlp:
        nlp_probs = nlp_result["emotion_probabilities"]
        combined = {e: round(float(nlp_probs.get(e, 0.0)), 4) for e in CANONICAL_EMOTIONS}
        source = "Whisper Transcript"
    elif has_prosody:
        combined = {e: round(prosody_probs[e], 4) for e in CANONICAL_EMOTIONS}
        source = "Acoustic Prosody (Pitch, Energy & Pause Dynamics)"
    else:
        combined = {e: (1.0 if e == "neutral" else 0.0) for e in CANONICAL_EMOTIONS}
        source = "Fallback"

    norm_sum = sum(combined.values()) or 1.0
    combined = {e: round(v / norm_sum, 4) for e, v in combined.items()}
    dom_emo = max(combined.items(), key=lambda x: x[1])[0]
    dom_conf = combined[dom_emo]
    behavior_name = BEHAVIOR_LABELS.get(dom_emo, dom_emo.title())

    cue_parts = []
    if has_prosody:
        aro_v = float(prosody_result.get("acoustic_arousal", 0.0))
        f0_sd = float(prosody_result.get("f0_std", 0.0))
        pause_pct = float(prosody_result.get("pause_ratio", 0.0)) * 100.0
        cue_parts.append(f"acoustic arousal {aro_v:+.2f}, pitch SD {f0_sd:.1f} Hz, pause ratio {pause_pct:.0f}%")
    if has_nlp:
        cue_parts.append(f"spoken text emotion '{nlp_result.get('dominant_emotion', dom_emo)}'")

    cues_str = " and ".join(cue_parts) if cue_parts else "available audio features"
    summary = (
        f"This audio exhibits {behavior_name} behavior ({dom_conf*100:.1f}% confidence), "
        f"driven by {cues_str}."
    )

    return {
        "dominant_emotion": dom_emo,
        "dominant_behavior": behavior_name,
        "confidence": dom_conf,
        "emotion_probabilities": combined,
        "source": source,
        "behavioral_summary": summary,
    }


def analyze_speech(
    audio_source: Any,
    transcribe: bool = True,
    extract_prosody: bool = True
) -> Dict[str, Any]:
    """
    Executes the dual-path speech analysis workflow.

    Args:
        audio_source: File path, BytesIO, or audio bytes.
        transcribe: Whether to run Whisper ASR (Path A).
        extract_prosody: Whether to extract acoustic biomarkers (Path B).

    Returns:
        dict: Complete results containing transcript, NLP analysis of transcript,
              acoustic features, quality diagnostics, and execution times.
    """
    overall_start = time.time()

    # Step 1: Decode, verify, and condition audio
    audio, sr, duration, diagnostics = load_and_preprocess_audio(audio_source)

    if diagnostics["is_silent"]:
        return {
            "success": False,
            "error": "The provided audio appears to be completely silent, empty, or unreadable.",
            "diagnostics": diagnostics,
            "duration_sec": duration
        }

    results: Dict[str, Any] = {
        "success": True,
        "duration_sec": duration,
        "diagnostics": diagnostics,
        "path_a_transcription": None,
        "path_a_nlp_result": None,
        "path_b_prosody": None
    }

    # ------------------------------------------------------------------------
    # Path A: Speech Transcription via Whisper ASR + Downstream NLP Analysis
    # ------------------------------------------------------------------------
    if transcribe:
        try:
            asr_start = time.time()
            asr_pipe = load_speech_asr_pipeline()

            # Run Whisper on audio array
            asr_output = asr_pipe(audio)
            transcript_text = asr_output.get("text", "").strip()
            asr_time = round(time.time() - asr_start, 2)

            results["path_a_transcription"] = {
                "transcript": transcript_text,
                "latency_sec": asr_time,
                "model_used": "OpenAI Whisper-tiny (Hugging Face)",
                "status": "Transcribed successfully" if transcript_text else "No speech detected"
            }

            # If speech text was recognized, run downstream NLP pipeline
            if transcript_text:
                nlp_res = analyze_text(transcript_text)
                nlp_res["pipeline_tag"] = "Speech transcription followed by text analysis"
                results["path_a_nlp_result"] = nlp_res
            else:
                results["path_a_nlp_result"] = {
                    "success": False,
                    "note": "Transcription returned empty text; downstream NLP skipped."
                }

        except Exception as e:
            logger.error("Whisper transcription error: %s", e)
            results["path_a_transcription"] = {
                "transcript": "",
                "error": f"Transcription error: {str(e)}",
                "status": "Error"
            }
            results["path_a_nlp_result"] = None

    # ------------------------------------------------------------------------
    # Path B: Vocal Feature Analysis (Librosa Acoustic Prosody)
    # ------------------------------------------------------------------------
    if extract_prosody:
        try:
            prosody_res = extract_vocal_features(audio, sr=sr)
            results["path_b_prosody"] = prosody_res
        except Exception as e:
            logger.error("Vocal feature extraction error: %s", e)
            results["path_b_prosody"] = {
                "success": False,
                "error": f"Feature extraction error: {str(e)}"
            }

    results["speech_behavior"] = classify_speech_behavior(
        results.get("path_a_nlp_result"),
        results.get("path_b_prosody"),
    )
    results["total_latency_sec"] = round(time.time() - overall_start, 2)
    return results
