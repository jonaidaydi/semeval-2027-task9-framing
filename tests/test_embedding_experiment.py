import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.special import expit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from semeval_framing.baseline_tfidf import official_style_metrics
from semeval_framing.embedding_experiment import (
    choose_candidate, decode_matrix, key_array, load_embeddings, score_matrix,
    threshold_candidates, fit_predict, prepare_kernel,
)
from semeval_framing.labels import FRAME_LABELS
from semeval_framing.november_experiment import GoldParagraph


class EmbeddingExperimentTests(unittest.TestCase):
    def test_metrics_match_official_style_including_none_and_absent_classes(self):
        gold = np.zeros((5, len(FRAME_LABELS)), dtype=bool)
        prediction = gold.copy()
        gold[0, 0] = gold[1, 1] = gold[2, 0] = gold[2, 1] = True
        prediction[0, 0] = prediction[1, 2] = prediction[3, 0] = True
        expected = official_style_metrics(decode_matrix(gold), decode_matrix(prediction))
        actual = score_matrix(gold, prediction, detailed=True)
        self.assertAlmostEqual(actual["micro_f1"], expected["micro_f1"])
        self.assertAlmostEqual(actual["macro_f1"], expected["macro_f1"])
        self.assertEqual(actual["per_label"]["None"]["tp"], 1)
        self.assertEqual(actual["per_label"]["None"]["fp"], 1)
        self.assertEqual(actual["per_label"]["None"]["fn"], 1)

    def test_cache_aligns_by_keys_and_rejects_stale_text_or_duplicate_key(self):
        first = GoldParagraph("a", 0, 1, "A", ())
        second = GoldParagraph("b", 0, 1, "B", ())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.npz"
            hashes = [hashlib.sha256(r.text.encode()).hexdigest() for r in (second, first)]
            np.savez(path, embeddings=[[0.0, 3.0], [4.0, 0.0]],
                     keys=key_array([second, first]), text_sha256=np.asarray(hashes))
            np.testing.assert_array_equal(load_embeddings(path, [first, second]), [[1, 0], [0, 1]])
            with self.assertRaisesRegex(ValueError, "text hash mismatch"):
                load_embeddings(path, [GoldParagraph("a", 0, 1, "X", ())])
            np.savez(path, embeddings=[[1.0, 2.0], [3.0, 4.0]],
                     keys=key_array([first, first]), text_sha256=np.asarray(hashes))
            with self.assertRaisesRegex(ValueError, "Duplicate embedding key"):
                load_embeddings(path, [first])

    def test_macro_preference_cannot_exceed_micro_loss_budget(self):
        candidates = [
            {"micro_f1": 0.50, "macro_f1": 0.40, "label_shrinkage": 0},
            {"micro_f1": 0.495, "macro_f1": 0.45, "label_shrinkage": 0.25},
            {"micro_f1": 0.494, "macro_f1": 0.60, "label_shrinkage": 0.5},
        ]
        self.assertIs(choose_candidate(candidates), candidates[1])

    def test_rare_labels_keep_global_threshold(self):
        gold = np.zeros((20, len(FRAME_LABELS)), dtype=int)
        gold[:3, 0] = 1
        gold[:10, 1] = 1
        probabilities = np.full(gold.shape, 0.2)
        probabilities[:10, 1] = 0.35
        candidates = threshold_candidates(gold, probabilities)
        for candidate in candidates:
            self.assertEqual(candidate["thresholds"][0], candidate["global_threshold"])
        candidate = next(c for c in candidates if c["global_threshold"] == 0.6
                         and c["label_shrinkage"] == 0.5)
        self.assertLess(candidate["thresholds"][1], 0.6)

    def test_precomputed_rbf_matches_direct_svc_with_fold_local_gamma(self):
        rng = np.random.default_rng(42)
        x = normalize(rng.normal(size=(24, 6)))
        y = (rng.random((24, 3)) > 0.5).astype(int)
        expected = OneVsRestClassifier(SVC(C=10, gamma="scale", class_weight="balanced"))
        expected.fit(x[:18], y[:18])
        parameters = {"family": "rbf", "C": 10.0, "balanced": True}
        model, scores = fit_predict(x[:18], y[:18], x[18:], parameters,
                                    prepare_kernel(x[:18], x[18:]))
        np.testing.assert_allclose(scores, expit(expected.decision_function(x[18:])), atol=1e-10)
        np.testing.assert_allclose(model.predict_scores(x[18:]), scores, atol=1e-10)

    def test_rbf_preserves_constant_labels_instead_of_sigmoid_half(self):
        rng = np.random.default_rng(21)
        x = normalize(rng.normal(size=(12, 4)))
        y = np.column_stack((np.zeros(12), np.ones(12), np.arange(12) % 2)).astype(int)
        _, scores = fit_predict(x, y, x[:2], {"family": "rbf", "C": 1, "balanced": False})
        np.testing.assert_array_equal(scores[:, 0], [0, 0])
        np.testing.assert_array_equal(scores[:, 1], [1, 1])


if __name__ == "__main__":
    unittest.main()
