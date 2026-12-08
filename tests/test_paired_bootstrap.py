import tempfile
import unittest
from pathlib import Path

import numpy as np

from semeval_framing.baseline_tfidf import build_label_encoder, official_style_metrics
from semeval_framing.embedding_experiment import decode_matrix, key_array
from semeval_framing.labels import FRAME_LABELS
from semeval_framing.november_experiment import GoldParagraph
from semeval_framing.paired_bootstrap import (
    aligned_predictions, compare, grouped_counts, scores_from_counts,
)


class PairedBootstrapTests(unittest.TestCase):
    def test_partial_cv_mask_cannot_be_bootstrapped_as_complete_evaluation(self):
        rows = [GoldParagraph("a", 0, 1, "A", ()), GoldParagraph("b", 0, 1, "B", ())]
        gold = np.zeros((2, len(FRAME_LABELS)), dtype=bool)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.npz"
            for evaluated in (np.asarray([True, False]), np.asarray([True]), np.asarray([1, 1])):
                np.savez(path, predictions=gold, labels=gold, keys=key_array(rows), evaluated=evaluated)
                with self.assertRaisesRegex(ValueError, "evaluated mask"):
                    aligned_predictions(path, rows)
            np.savez(path, predictions=gold, labels=gold, keys=key_array(rows), evaluated=np.ones(2, dtype=bool))
            np.testing.assert_array_equal(aligned_predictions(path, rows), gold)

    def test_key_permutation_aligns_predictions_and_changed_gold_is_rejected(self):
        rows = [GoldParagraph("a", 0, 1, "A", (FRAME_LABELS[0],)),
                GoldParagraph("b", 0, 1, "B", ())]
        gold = build_label_encoder().transform([r.labels for r in rows])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.npz"
            np.savez(path, predictions=gold[::-1], labels=gold[::-1], keys=key_array(rows[::-1]))
            np.testing.assert_array_equal(aligned_predictions(path, rows), gold)
            wrong_gold = gold[::-1].copy()
            wrong_gold[0, 2] = 1
            np.savez(path, predictions=gold[::-1], labels=wrong_gold, keys=key_array(rows[::-1]))
            with self.assertRaisesRegex(ValueError, "Cached gold"):
                aligned_predictions(path, rows)
            np.savez(path, predictions=gold, labels=gold, keys=key_array([rows[0], rows[0]]))
            with self.assertRaisesRegex(ValueError, "Duplicate prediction"):
                aligned_predictions(path, rows)

    def test_repeated_group_counts_match_expanded_official_metrics_with_none(self):
        y = np.zeros((4, len(FRAME_LABELS)), dtype=bool)
        y[0, 0] = y[2, 1] = True
        prediction = y.copy()
        prediction[0, 0] = False
        prediction[3, 2] = True
        counts = grouped_counts(y, prediction, ["a", "a", "b", "b"])
        # Two copies of a and one of b must repeat both rows of each group.
        actual = scores_from_counts(2 * counts[0] + counts[1])
        expanded = [0, 1, 0, 1, 2, 3]
        expected = official_style_metrics(decode_matrix(y[expanded]), decode_matrix(prediction[expanded]))
        for metric in expected:
            self.assertAlmostEqual(actual[metric], expected[metric])

    def test_identical_systems_have_exactly_zero_paired_difference(self):
        y = np.zeros((5, len(FRAME_LABELS)), dtype=bool)
        y[0, 0] = y[3, 1] = True
        prediction = y.copy()
        prediction[4, 0] = True
        report = compare(y, prediction, prediction, ["a", "a", "a", "b", "b"], resamples=31)
        for metric in report["comparison"].values():
            self.assertEqual(metric["delta_candidate_minus_baseline"], 0)
            self.assertEqual(metric["delta_percentile_95_interval"], [0, 0])
            self.assertEqual(metric["bootstrap_fraction_delta_zero"], 1)


if __name__ == "__main__":
    unittest.main()
