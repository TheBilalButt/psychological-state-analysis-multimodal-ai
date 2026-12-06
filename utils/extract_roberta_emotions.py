"""
Extracts chunk-level DistilRoBERTa emotion trajectory features for all participants
in data/daic_woz/features_cache.pkl and updates the cache.
"""

import logging
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import pipeline

from config import TEXT_EMOTION_MODEL, CANONICAL_EMOTIONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PsychStateAI.RoBERTaFeatures")

CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "daic_woz" / "features_cache.pkl"


def chunk_words(text: str, chunk_size: int = 80, stride: int = 60):
    words = str(text).split()
    if not words:
        return ["neutral"]
    if len(words) <= chunk_size:
        return [" ".join(words)]
    chunks = []
    for start in range(0, len(words), stride):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks[:24]


def main():
    df = pd.read_pickle(CACHE_PATH)
    logger.info("Loading %s...", TEXT_EMOTION_MODEL)
    clf = pipeline(
        "text-classification",
        model=TEXT_EMOTION_MODEL,
        top_k=None,
        truncation=True,
        max_length=256,
        device=-1,
    )

    emo_rows = []
    for idx, row in df.iterrows():
        chunks = chunk_words(row.get("raw_text", ""))
        preds = clf(chunks, batch_size=16)
        mat = np.zeros((len(preds), len(CANONICAL_EMOTIONS)), dtype=np.float32)
        for i, p_list in enumerate(preds):
            score_map = {d["label"].lower(): float(d["score"]) for d in p_list}
            for j, emo in enumerate(CANONICAL_EMOTIONS):
                mat[i, j] = score_map.get(emo, 0.0)

        feats = {}
        for j, emo in enumerate(CANONICAL_EMOTIONS):
            col = mat[:, j]
            feats[f"txt_emo_{emo}_mean"] = float(np.mean(col))
            feats[f"txt_emo_{emo}_std"] = float(np.std(col))
            feats[f"txt_emo_{emo}_q90"] = float(np.percentile(col, 90))
            feats[f"txt_emo_{emo}_max"] = float(np.max(col))

        feats["txt_emo_sad_minus_joy"] = feats["txt_emo_sadness_mean"] - feats["txt_emo_joy_mean"]
        feats["txt_emo_neg_sum"] = (
            feats["txt_emo_sadness_mean"]
            + feats["txt_emo_fear_mean"]
            + feats["txt_emo_anger_mean"]
            + feats["txt_emo_disgust_mean"]
        )
        emo_rows.append(feats)
        if (idx + 1) % 30 == 0 or (idx + 1) == len(df):
            logger.info("Processed %d/%d participants", idx + 1, len(df))

    emo_df = pd.DataFrame(emo_rows, index=df.index)
    # Drop old txt_emo_* if re-running
    drop_cols = [c for c in df.columns if c.startswith("txt_emo_")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    df = pd.concat([df, emo_df], axis=1)
    df.to_pickle(CACHE_PATH)
    logger.info("Updated %s with %d DistilRoBERTa emotion features (total cols=%d)", CACHE_PATH, emo_df.shape[1], df.shape[1])


if __name__ == "__main__":
    main()
