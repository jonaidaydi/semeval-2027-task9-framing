import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from semeval_framing import fusion_experiment as fusion
from semeval_framing.november_experiment import GoldParagraph, sha256


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [GoldParagraph("a", 0, 5, "alpha", ("Political",)),
                     GoldParagraph("b", 0, 4, "beta", ()),
                     GoldParagraph("c", 0, 5, "gamma", ("Economic",))]
        self.dev = [GoldParagraph("d", 0, 5, "delta", ())]

    def test_keyed_minilm_reordering_and_modified_text_are_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.npz"
            order = [2, 0, 1]
            vectors = np.eye(3)
            np.savez(path, embeddings=vectors[order],
                     keys=fusion.key_array([self.rows[i] for i in order]),
                     text_sha256=np.asarray([hashlib.sha256(self.rows[i].text.encode()).hexdigest() for i in order]))
            np.testing.assert_array_equal(fusion.load_minilm(path, self.rows[:2], self.rows[2:]), vectors)
            changed = GoldParagraph("a", 0, 5, "ALPHA", ("Political",))
            with self.assertRaisesRegex(ValueError, "text hash mismatch"):
                fusion.load_minilm(path, [changed, self.rows[1]], self.rows[2:])

    def test_legacy_migration_reuses_exact_gold_and_rejects_material_change(self):
        indices = [0, 2]
        qwen = np.eye(4)
        original = np.eye(4)
        keyed = original.copy()
        keyed[0, 1] = 1e-7
        source = {"qwen_training_vectors_sha256": fusion.vector_hash(qwen[indices]),
                  "minilm_training_vectors_sha256": fusion.vector_hash(original[indices])}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "reference.npy"
            np.save(path, original[[0, 2, 1]])
            source["minilm_embeddings_sha256"] = sha256(path)
            with patch.object(fusion, "load_minilm", return_value=original[[0, 2, 1]]):
                actual, audit = fusion.verify_final_embeddings(source, qwen, keyed, self.rows,
                                                               indices, [self.rows[1]], path)
                np.testing.assert_array_equal(actual, original)
                self.assertTrue(audit["minilm_gold_replaced"])
                changed = keyed.copy()
                changed[0, 1] = 1e-3
                with self.assertRaisesRegex(ValueError, "differs materially"):
                    fusion.verify_final_embeddings(source, qwen, changed, self.rows,
                                                   indices, [self.rows[1]], path)
            path.write_bytes(b"changed reference")
            with self.assertRaisesRegex(ValueError, "Reference MiniLM cache hash"):
                fusion.verify_final_embeddings(source, qwen, keyed, self.rows,
                                               indices, [self.rows[1]], path)

    def test_finalization_uses_frozen_report_parameters_and_thresholds(self):
        self.dev = [GoldParagraph("d", 0, 5, "alpha", ())]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.json"
            config.write_text(json.dumps({"development": {"participants": "unused", "articles": "unused"},
                                          "scorer": "unused"}))
            split = root / "split.json"
            split.write_text(json.dumps({"validation_documents": ["c"]}))
            qwen, minilm = np.eye(4), np.eye(4)
            q_path, m_path = root / "q.npz", root / "m.npz"
            q_path.write_bytes(b"keyed qwen")
            m_path.write_bytes(b"keyed minilm")
            selected = {"qwen_weight": 0.25, "thresholds": [0.7] * 14}
            source = {"config_sha256": sha256(config), "all_labeled_sha256": fusion.dataset_hash(self.rows),
                      "split_path": str(split), "split_sha256": sha256(split),
                      "qwen_training_vectors_sha256": fusion.vector_hash(qwen[:2]),
                      "minilm_training_vectors_sha256": fusion.vector_hash(minilm[:2]),
                      "qwen_parameters": {"C": 2.7, "balanced": False},
                      "minilm_parameters": {"C": 0.42, "balanced": False}, "selected": selected}
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(source))

            def fake_fit(train, y, evaluation, parameters):
                return {"parameters": parameters}, np.full((len(evaluation), 14), 0.6)

            def fake_package(predictions, rows, path):
                path.write_bytes(b"test archive")
                return {"rows": len(rows)}

            with patch.object(fusion, "load_data", return_value=(self.rows, self.rows)), \
                    patch.object(fusion, "read_participants", return_value=self.dev), \
                    patch.object(fusion, "load_embeddings", side_effect=[qwen, minilm]), \
                    patch.object(fusion, "fit_predict", side_effect=fake_fit) as fitted, \
                    patch.object(fusion, "load_scorer", return_value=None), \
                    patch.object(fusion, "official_check", return_value={"format_valid": True}), \
                    patch.object(fusion, "package_predictions", side_effect=fake_package), \
                    patch.object(fusion, "QWEN_PARAMETERS", {"C": 999, "balanced": True}), \
                    patch.object(fusion, "MINILM_PARAMETERS", {"C": 999, "balanced": True}):
                report = fusion.finalize(config, q_path, m_path, selection_path, root / "out")
            self.assertEqual(fitted.call_args_list[0].args[3], source["qwen_parameters"])
            self.assertEqual(fitted.call_args_list[1].args[3], source["minilm_parameters"])
            self.assertEqual(report["selected"], selected)
            self.assertEqual(report["qwen_parameters"], source["qwen_parameters"])
            self.assertEqual(report["minilm_parameters"], source["minilm_parameters"])
            self.assertEqual(len(report["released_data_text_overlap_audit"]), 1)
            stored = joblib.load(root / "out/models.joblib")
            self.assertEqual(stored["qwen_parameters"], source["qwen_parameters"])
            with np.load(root / "out/development_probabilities.npz") as data:
                self.assertFalse(data["predictions"].any())  # frozen .7, not default .5


if __name__ == "__main__":
    unittest.main()
