"""Check that stacking cannot expose selection labels through base OOF."""

import tempfile
import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from semeval_framing import meta_experiment as meta
from semeval_framing.november_experiment import GoldParagraph, document_groups


class NestedMetaTests(unittest.TestCase):
    def test_unknown_bare_embedding_cache_is_rejected_even_when_row_count_matches(self):
        row = GoldParagraph("doc", 0, 4, "text", ())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.npy"
            np.save(path, np.ones((1, 384)) / np.sqrt(384))
            with self.assertRaisesRegex(ValueError, "Unknown or mismatched"):
                meta.load_embeddings(path, [row], [])

    def test_keyed_cache_reorders_vectors_and_rejects_modified_text(self):
        rows = [GoldParagraph("a", 0, 5, "alpha", ()), GoldParagraph("b", 0, 4, "beta", ())]
        vectors = np.zeros((2, 384))
        vectors[0, 0] = 1
        vectors[1, 1] = 1
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.npz"
            np.savez(path, embeddings=vectors,
                     keys=np.asarray([["b", "0", "4"], ["a", "0", "5"]]),
                     text_sha256=np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in rows[::-1]]),
                     model_name=np.asarray(meta.EMBEDDING_MODEL))
            np.testing.assert_array_equal(meta.load_embeddings(path, rows[:1], rows[1:]), vectors[::-1])
            changed = GoldParagraph("a", 0, 5, "ALPHA", ())
            with self.assertRaisesRegex(ValueError, "text hash mismatch"):
                meta.load_embeddings(path, [changed], rows[1:])

    def test_base_features_exclude_meta_validation_groups_at_both_levels(self):
        rows = [GoldParagraph(f"doc{i}", 0, 5, f"paragraph {i}",
                              (meta.FRAME_LABELS[i % meta.N_LABELS],)) for i in range(8)]
        groups = document_groups(rows)
        masks = {r.document_id: 1 << i for i, r in enumerate(rows)}
        most_recent_prediction_rows = []
        audited_meta_fits = []

        def fake_fit_base(training, embeddings):
            return sum(masks[r.document_id] for r in training)

        def fake_base_predict(model, validation, embeddings):
            most_recent_prediction_rows[:] = validation
            for row in validation:
                self.assertEqual(model & masks[row.document_id], 0)
            return np.full((len(validation), 3 * meta.BLOCK_SIZE), model, dtype=float)

        def fake_fit_meta(features, y, config):
            seen = 0
            for value in features[:, 0]:
                seen |= int(value)
            # The last base call predicts the held-out selection groups. No
            # feature used to fit this meta model may depend on their labels.
            for row in most_recent_prediction_rows:
                self.assertEqual(seen & masks[row.document_id], 0)
            audited_meta_fits.append(seen)
            return None

        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(meta, "fit_base", side_effect=fake_fit_base), \
                patch.object(meta, "base_predict", side_effect=fake_base_predict), \
                patch.object(meta, "fit_meta", side_effect=fake_fit_meta), \
                patch.object(meta, "meta_predict", side_effect=lambda models, f, c:
                             np.full((len(f), meta.N_LABELS), 0.1)), \
                patch.object(meta, "THRESHOLDS", (0.5,)):
            meta.select_meta(rows, np.zeros((len(rows), 2)), groups, Path(temporary), n_splits=2)
        self.assertEqual(len(audited_meta_fits), 24)

    def test_meta_accepts_absent_frame_without_fabricating_positive_probability(self):
        config = {"scope": "local", "C": 0.1, "balanced": False}
        features = np.random.default_rng(42).random((8, 3 * meta.BLOCK_SIZE))
        y = np.zeros((8, meta.N_LABELS), dtype=int)
        y[:, 1] = 1
        models = meta.fit_meta(features, y, config)
        probability = meta.meta_predict(models, features, config)
        np.testing.assert_array_equal(probability[:, 0], np.zeros(8))
        np.testing.assert_array_equal(probability[:, 1], np.ones(8))


if __name__ == "__main__":
    unittest.main()
