"""
Facial Expression Recognition (FER) Module
Psychological State Analysis Using Multimodal AI

Implements:
1. OpenCV Face Detection & Multi-Face Handling
2. Vision Transformer (ViT) Expression Classification
3. Canonical Taxonomy Normalization & Valence-Arousal Projection
4. Academic Disclaimers on Facial Masking & Affective Expression Limits
"""

import time
import logging
import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, List, Optional, Tuple

from config import (
    CANONICAL_EMOTIONS,
    FACE_LABEL_MAPPING,
    EMOTION_VALENCE_AROUSAL
)
from utils.preprocessing import detect_faces
from utils.model_loader import load_face_emotion_pipeline

logger = logging.getLogger("PsychStateAI.FaceAnalysis")

# Eye cascade for head tilt and roll estimation
_EYE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_eye.xml"
_EYE_CASCADE = cv2.CascadeClassifier(_EYE_CASCADE_PATH)


def estimate_head_tilt(crop_bgr: np.ndarray, face_box: Tuple[int, int, int, int]) -> Dict[str, Any]:
    """
    Estimates 3D Head Pose Tilt (Pitch, Yaw, Roll) from the cropped facial region.
    
    Academic Context (Supervisor Annotation 'image: tilt'):
    In clinical affective computing (Alghowinem et al., 2013; Scherer et al., 2014),
    downward head tilt (cervical flexion / postural droop) and reduced head kinetic
    variability correlate significantly with psychomotor retardation and clinical depression.
    """
    x, y, w, h = face_box
    h_crop, w_crop = crop_bgr.shape[:2]
    
    pitch_deg = 0.0
    yaw_deg = 0.0
    roll_deg = 0.0
    tilt_status = "Upright & Centered"
    research_note = "Head orientation is upright and attentive."

    try:
        gray_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        # Search for eyes in upper 65% of face
        upper_face = gray_crop[:int(h_crop * 0.65), :]
        eyes = _EYE_CASCADE.detectMultiScale(upper_face, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))

        if len(eyes) >= 2:
            # Sort by X coordinate: left eye (viewer's left) and right eye
            sorted_eyes = sorted(eyes, key=lambda b: b[0])
            e1 = sorted_eyes[0]
            e2 = sorted_eyes[-1]

            cx1 = e1[0] + e1[2] / 2.0
            cy1 = e1[1] + e1[3] / 2.0
            cx2 = e2[0] + e2[2] / 2.0
            cy2 = e2[1] + e2[3] / 2.0

            # Roll (lateral tilt angle)
            dx = cx2 - cx1
            dy = cy2 - cy1
            roll_deg = round(float(np.degrees(np.arctan2(dy, dx))), 1)

            # Yaw (head turn angle based on asymmetry of eye midpoint from face centerline)
            eye_mid_x = (cx1 + cx2) / 2.0
            face_center_x = w_crop / 2.0
            yaw_ratio = (eye_mid_x - face_center_x) / (w_crop / 2.0 + 1e-5)
            yaw_deg = round(float(np.clip(yaw_ratio * 40.0, -45.0, 45.0)), 1)

            # Pitch (downward head drooping: eye vertical position relative to expected eye height)
            eye_mid_y = (cy1 + cy2) / 2.0
            # Standard neutral eyes appear around 35-40% from top of face box
            pitch_ratio = (eye_mid_y / float(h_crop)) - 0.38
            pitch_deg = round(float(np.clip(pitch_ratio * 60.0, -35.0, 35.0)), 1)
        else:
            # Fallback estimation using face box aspect ratio
            aspect = float(h) / float(w + 1e-5)
            if aspect > 1.3:
                pitch_deg = -12.0  # downward foreshortening
            elif aspect < 1.05:
                pitch_deg = 8.0   # upward tilt

        # Interpret clinical posture
        if pitch_deg < -8.0:
            tilt_status = "Downward Head Droop"
            research_note = (
                f"Negative head pitch ({pitch_deg}° drooping). Clinically associated with psychomotor "
                "deactivation, psychomotor slowing, and gaze aversion in depression (Scherer et al., 2014)."
            )
        elif abs(yaw_deg) > 15.0:
            direction = "Right" if yaw_deg > 0 else "Left"
            tilt_status = f"Lateral Turn ({direction})"
            research_note = f"Head turned {abs(yaw_deg)}° to the {direction}, reflecting eye-contact avoidance or aversive visual focus."
        elif abs(roll_deg) > 10.0:
            tilt_status = "Sideways Head Tilt"
            research_note = f"Head laterally tilted by {roll_deg}°, indicating contemplative or asymmetrical affect."
        else:
            tilt_status = "Upright & Frontal"
            research_note = "Frontal eye-level orientation consistent with neutral or attentive social engagement."

    except Exception as e:
        logger.debug("Head tilt estimation fallback: %s", e)

    return {
        "pitch_deg": pitch_deg,
        "yaw_deg": yaw_deg,
        "roll_deg": roll_deg,
        "status": tilt_status,
        "research_note": research_note
    }


def analyze_facial_expressions(
    image_input: Any,
    selected_face_idx: int = 0
) -> Dict[str, Any]:
    """
    Detects faces in image/webcam frame and analyzes facial expressions.

    Args:
        image_input: PIL Image, numpy array, bytes, or image file path.
        selected_face_idx: 0-indexed index of face to analyze in detail.

    Returns:
        dict: Complete face detection coordinates, emotion distributions,
              dominant expression, and research notes.
    """
    start_time = time.time()

    # Step 1: Detect faces using OpenCV Haar Cascade
    detected_faces, annotated_image = detect_faces(image_input)

    if not detected_faces:
        return {
            "success": False,
            "face_count": 0,
            "error": "No human faces detected in the provided image/video frame.",
            "annotated_image": annotated_image,
            "latency_ms": round((time.time() - start_time) * 1000, 1)
        }

    total_faces = len(detected_faces)
    # Ensure selected index is within bounds
    target_idx = max(0, min(selected_face_idx, total_faces - 1))
    target_face = detected_faces[target_idx]

    # Step 2: Run Vision Transformer Pipeline on cropped face
    vit_pipe = load_face_emotion_pipeline()
    crop_pil = target_face["crop_pil"]

    raw_preds = vit_pipe(crop_pil)

    # Normalize emotion labels to canonical taxonomy
    emotion_probs = {e: 0.0 for e in CANONICAL_EMOTIONS}

    for item in raw_preds:
        raw_label = item.get("label", "").lower()
        score = float(item.get("score", 0.0))
        # Map label if needed (e.g., happy -> joy, sad -> sadness)
        canon_label = FACE_LABEL_MAPPING.get(raw_label, raw_label)
        if canon_label in emotion_probs:
            emotion_probs[canon_label] = round(score, 4)

    # Re-normalize sum to 1.0
    total_p = sum(emotion_probs.values())
    if total_p > 0:
        emotion_probs = {k: round(v / total_p, 4) for k, v in emotion_probs.items()}

    dominant_emotion = max(emotion_probs.items(), key=lambda x: x[1])[0]
    dominant_confidence = emotion_probs[dominant_emotion]

    # Step 3: Compute continuous Valence & Arousal Coordinates
    valence = 0.0
    arousal = 0.0
    for emo, p in emotion_probs.items():
        coords = EMOTION_VALENCE_AROUSAL.get(emo, {"valence": 0.0, "arousal": 0.0})
        valence += p * coords["valence"]
        arousal += p * coords["arousal"]

    # Step 4: Estimate 3D Head Pose Tilt (Pitch, Yaw, Roll)
    head_tilt_data = estimate_head_tilt(target_face["crop_bgr"], target_face["box"])

    # Step 5: Multi-face metadata
    faces_summary = []
    for f in detected_faces:
        faces_summary.append({
            "index": f["index"],
            "box": f["box"],
            "area": f["area"],
            "is_primary": f["is_primary"],
            "is_selected": (f["index"] - 1 == target_idx)
        })

    latency_ms = round((time.time() - start_time) * 1000, 1)

    return {
        "success": True,
        "face_count": total_faces,
        "selected_face_index": target_idx + 1,
        "selected_face_crop": crop_pil,
        "annotated_image": annotated_image,
        "all_faces_meta": faces_summary,
        "dominant_emotion": dominant_emotion,
        "confidence": round(dominant_confidence, 4),
        "emotion_probabilities": emotion_probs,
        "valence": round(valence, 3),
        "arousal": round(arousal, 3),
        "head_tilt": head_tilt_data,
        "model_used": "ViT Facial Emotions (dima806/facial_emotions_image_detection)",
        "latency_ms": latency_ms,
        "scientific_disclaimer": (
            "SCIENTIFIC NOTICE: Visible facial expressions reflect surface muscle movement "
            "(Action Units). They CANNOT diagnose internal affective disorders or verify authentic "
            "psychological state, as individuals frequently display social smiling or masking."
        )
    }
