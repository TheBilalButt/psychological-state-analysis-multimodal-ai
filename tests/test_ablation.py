"""
Unit Tests for Multimodal Ablation Study & Modality Combination Benchmark
Psychological State Analysis Using Multimodal AI
"""

import unittest
import numpy as np
import pandas as pd
from modules.multimodal_ablation import (
    evaluate_modality_prediction_vectors,
    AVEC_2017_LITERATURE_BASELINE,
    MODALITY_CONFIGURATIONS
)


class TestMultimodalAblation(unittest.TestCase):

    def setUp(self):
        self.y_true = np.array(["control", "control", "depressed", "depressed"])
        self.classes = ["control", "depressed"]
        
        # Text model probabilities (control, depressed)
        self.text_probs = np.array([
            [0.9, 0.1],
            [0.8, 0.2],
            [0.1, 0.9],
            [0.2, 0.8]
        ])
        
        # Speech model probabilities
        self.speech_probs = np.array([
            [0.85, 0.15],
            [0.75, 0.25],
            [0.15, 0.85],
            [0.30, 0.70]
        ])
        
        # Vision model probabilities
        self.vision_probs = np.array([
            [0.80, 0.20],
            [0.70, 0.30],
            [0.20, 0.80],
            [0.25, 0.75]
        ])

    def test_weighted_confidence_fusion(self):
        results = evaluate_modality_prediction_vectors(
            y_true=self.y_true,
            text_probs=self.text_probs,
            speech_probs=self.speech_probs,
            vision_probs=self.vision_probs,
            classes=self.classes,
            fusion_strategy="weighted_confidence"
        )
        self.assertTrue(results["success"])
        self.assertIn("results_table", results)
        df = results["results_table"]
        self.assertEqual(len(df), 7)  # All 7 configurations present
        self.assertGreaterEqual(results["trimodal_f1"], 0.9)

    def test_majority_voting_fusion(self):
        results = evaluate_modality_prediction_vectors(
            y_true=self.y_true,
            text_probs=self.text_probs,
            speech_probs=self.speech_probs,
            vision_probs=self.vision_probs,
            classes=self.classes,
            fusion_strategy="majority_vote"
        )
        self.assertTrue(results["success"])
        self.assertIn("results_table", results)
        df = results["results_table"]
        self.assertEqual(len(df), 7)

    def test_avec_literature_baseline(self):
        self.assertIn("trimodal_baseline_f1", AVEC_2017_LITERATURE_BASELINE)
        self.assertEqual(AVEC_2017_LITERATURE_BASELINE["trimodal_baseline_f1"], 0.702)


if __name__ == "__main__":
    unittest.main()
