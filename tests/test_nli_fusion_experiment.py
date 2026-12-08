import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from semeval_framing import nli_fusion_experiment as experiment
from semeval_framing.labels import FRAME_LABELS
from semeval_framing.november_experiment import GoldParagraph, sha256


class NliFusionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [GoldParagraph(f"doc{i:02}", 0, 20, f"paragraph token{i} news",
                     (FRAME_LABELS[i % 2],)) for i in range(13)]
        # Two documents with identical text must stay in the same group.
        self.rows[1] = GoldParagraph("doc01", 0, 20, self.rows[0].text, (FRAME_LABELS[1],))
        rng = np.random.default_rng(42)
        self.qwen = rng.normal(size=(13, 5))
        self.qwen /= np.linalg.norm(self.qwen, axis=1, keepdims=True)
        self.nli = rng.normal(size=(13, 14))

    def cache(self, root, rows=None, vectors=None, order=None):
        rows = self.rows if rows is None else rows
        vectors = self.nli if vectors is None else vectors
        order = list(range(len(rows))) if order is None else order
        path = root / "features.npz"
        np.savez(path, features=vectors[order], keys=experiment.key_array([rows[i] for i in order]),
                 text_sha256=np.asarray([hashlib.sha256(rows[i].text.encode()).hexdigest() for i in order]))
        manifest = {"complete": True, "label_order": list(FRAME_LABELS),
                    "feature_definition": "entailment_minus_contradiction", "features_sha256": sha256(path)}
        path.with_suffix(".json").write_text(json.dumps(manifest))
        return path

    def test_nli_alignment_hashes_completion_and_column_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self.cache(Path(temporary), order=list(reversed(range(13))))
            np.testing.assert_array_equal(experiment.load_nli(path, self.rows), self.nli)
            changed = GoldParagraph(self.rows[0].document_id, 0, 20, "changed", self.rows[0].labels)
            with self.assertRaisesRegex(ValueError, "text hash mismatch"):
                experiment.load_nli(path, [changed])
            manifest_path = path.with_suffix(".json")
            original = json.loads(manifest_path.read_text())
            for change, message in [({"complete": False}, "not complete"),
                                    ({"label_order": list(reversed(FRAME_LABELS))}, "label_order"),
                                    ({"features_sha256": None}, "missing features_sha256"),
                                    ({"features_sha256": "wrong"}, "file hash")]:
                manifest_path.write_text(json.dumps({**original, **change}))
                with self.assertRaisesRegex(ValueError, message):
                    experiment.load_nli(path, self.rows)
            self.cache(Path(temporary), order=[0, 0, *range(2, 13)])
            with self.assertRaisesRegex(ValueError, "Duplicate NLI"):
                experiment.load_nli(path, self.rows)

    def test_preprocessing_learns_only_fit_rows_and_keeps_fixed_block_scale(self):
        rows = [GoldParagraph("a", 0, 10, "known alpha", ()),
                GoldParagraph("b", 0, 10, "known beta", ())]
        held = [GoldParagraph("c", 0, 10, "unseenonly gamma", ())]
        nli = np.vstack((np.zeros(14), np.full(14, 2.0)))
        qwen = np.eye(2)
        blocks = experiment.FeatureBlocks("qwen_word_nli", experiment.RECIPE).fit(rows, qwen, nli)
        transformed = blocks.transform(held, np.asarray([[.6, .8]]), np.full((1, 14), 101.0))
        self.assertTrue(sparse.issparse(transformed))
        self.assertNotIn("unseenonly", blocks.word.vocabulary_)
        np.testing.assert_array_equal(blocks.nli.mean_, np.ones(14))
        np.testing.assert_allclose(transformed.toarray()[0, :2], [.6, .8])
        np.testing.assert_allclose(transformed.toarray()[0, -14:], 100 / np.sqrt(14))
        self.assertEqual(transformed[:, 2:-14].nnz, 0)
        # No joint L2 normalization may shrink the Qwen block after concatenation.
        np.testing.assert_allclose(np.linalg.norm(transformed.toarray()[0, :2]), 1.0)

    def test_nested_run_excludes_holdout_and_groups_duplicate_texts(self):
        with tempfile.TemporaryDirectory() as temporary, threadpool_limits(limits=1):
            root = Path(temporary)
            config = root / "config.json"
            scorer = Path(__file__).parent / "fixtures" / "synthetic_scorer.py"
            config.write_text(json.dumps({"scorer": str(scorer)}))
            split = root / "split.json"
            split.write_text(json.dumps({"validation_documents": [self.rows[-1].document_id]}))
            qwen = root / "qwen.npz"
            np.savez(qwen, embeddings=self.qwen, keys=experiment.key_array(self.rows),
                     text_sha256=np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in self.rows]))
            nli = self.cache(root)
            original_fit, original_transform = experiment.FeatureBlocks.fit, experiment.FeatureBlocks.transform
            fitted_sets = []

            def fit(blocks, rows, q, n):
                ids = {r.document_id for r in rows}
                self.assertNotIn(self.rows[-1].document_id, ids)
                self.assertEqual("doc00" in ids, "doc01" in ids)
                blocks.test_training_ids = ids
                blocks.test_training_texts = {experiment.normalise(r.text) for r in rows}
                fitted_sets.append(ids)
                return original_fit(blocks, rows, q, n)

            def transform(blocks, rows, q, n):
                ids = {r.document_id for r in rows}
                if ids != blocks.test_training_ids:
                    self.assertFalse(ids & blocks.test_training_ids)
                    self.assertFalse({experiment.normalise(r.text) for r in rows} & blocks.test_training_texts)
                return original_transform(blocks, rows, q, n)

            # Use all fifteen predeclared candidates, including constant target columns.
            with patch.object(experiment, "load_data", return_value=(self.rows, self.rows)), \
                    patch.object(experiment.FeatureBlocks, "fit", fit), \
                    patch.object(experiment.FeatureBlocks, "transform", transform):
                report = experiment.run(config, split, qwen, nli, root / "out", threads=1)
            self.assertEqual(len(report["parameters"]), 15)
            self.assertEqual(report["training_rows"], 12)
            self.assertFalse(report["holdout_evaluated"])
            self.assertEqual(len(report["nested_folds"]), 3)
            self.assertEqual(len(report["candidate_selection_evidence"]), 15)
            self.assertGreater(len(fitted_sets), 40)
            with np.load(root / "out/nested_predictions.npz") as result:
                self.assertEqual(result["predictions"].shape, (12, 14))
                self.assertFalse(result["predictions"][:, 2:].any())
                self.assertNotIn(self.rows[-1].document_id, result["keys"][:, 0])
            self.assertEqual(report["official_nested"]["micro_f1"], report["nested_cv"]["micro_f1"])

    def test_locked_fit_uses_saved_recipe_and_thresholds_and_rejects_cache_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.json"
            config.write_text(json.dumps({"scorer": "unused", "development": {"participants": "unused", "articles": "unused"}}))
            split = root / "split.json"
            split.write_text(json.dumps({"validation_documents": [self.rows[-1].document_id]}))
            nli = self.cache(root)
            qwen = root / "qwen.npz"
            qwen.write_bytes(b"mock qwen file")
            source = {"nested_cv_complete": True, "environment": experiment.environment(),
                      **experiment.cache_identity(qwen, nli), "config_sha256": sha256(config),
                      "split_sha256": sha256(split), "split_path": str(split),
                      "all_labeled_sha256": experiment.dataset_hash(self.rows),
                      "training_pool_sha256": experiment.dataset_hash(self.rows[:-1]),
                      "recipe": {**experiment.RECIPE, "nli_divisor": 9.0},
                      "selected": {"family": "nli", "C": .42, "balanced": False, "thresholds": [.7] * 14}}
            selected = root / "report.json"
            selected.write_text(json.dumps(source))
            dev = [GoldParagraph("development", 0, 10, "new words", ())]

            def fake_fit(rows, q, n, y, evaluation, eq, en, parameters, recipe):
                return {"selected": parameters, "recipe": recipe}, np.full((len(evaluation), 14), .6)

            def fake_package(predictions, rows, path):
                path.write_bytes(b"mock zip")
                return {"rows": len(rows)}

            with patch.object(experiment, "load_data", return_value=(self.rows, self.rows)), \
                    patch.object(experiment, "read_participants", return_value=dev), \
                    patch.object(experiment, "load_embeddings", return_value=np.ones((14, 5))), \
                    patch.object(experiment, "load_nli", return_value=np.ones((14, 14))), \
                    patch.object(experiment, "fit_predict", side_effect=fake_fit) as fitted, \
                    patch.object(experiment, "RECIPE", {"broken": True}), \
                    patch.object(experiment, "load_scorer", return_value=None), \
                    patch.object(experiment, "official_check", return_value={"format_valid": True}), \
                    patch.object(experiment, "package_predictions", side_effect=fake_package):
                report = experiment.locked_fit(config, qwen, nli, selected, root / "out")
            self.assertEqual(fitted.call_args.args[-1], source["recipe"])
            self.assertEqual(fitted.call_args.args[-2], source["selected"])
            self.assertFalse(report["selection_changed"])
            stored = joblib.load(root / "out/models.joblib")
            self.assertEqual(stored["recipe"]["nli_divisor"], 9.0)
            with np.load(root / "out/predictions.npz") as predictions:
                self.assertFalse(predictions["predictions"].any())
            qwen.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "cache changed"):
                experiment.locked_fit(config, qwen, nli, selected, root / "bad")

    def test_cli_finalizer_artifact_loads_and_predicts_in_fresh_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            articles = root / "articles"
            articles.mkdir()
            rows = [GoldParagraph(f"{r.document_id}.txt", 0, len(r.text), r.text, r.labels) for r in self.rows]
            dev = GoldParagraph("development.txt", 0, 19, "unseen report words", ())
            for row in [*rows, dev]:
                (articles / row.document_id).write_text(row.text, encoding="utf-8")
            annotations, participants = root / "gold.tsv", root / "participants.tsv"
            experiment.write_predictions(annotations, rows, [row.labels for row in rows])
            participants.write_text(f"{dev.document_id}\t0\t{dev.end}\n", encoding="utf-8")
            config = root / "config.json"
            config.write_text(json.dumps({
                "scorer": str(Path(__file__).parent / "fixtures/synthetic_scorer.py"),
                "main": {"annotations": str(annotations), "articles": str(articles)},
                "development": {"participants": str(participants), "articles": str(articles)}}))
            split = root / "split.json"
            split.write_text(json.dumps({"validation_documents": [rows[-1].document_id]}))
            nli = self.cache(root, rows=[*rows, dev], vectors=np.vstack((self.nli, np.zeros(14))))
            qwen = root / "qwen.npz"
            np.savez(qwen, embeddings=np.vstack((self.qwen, self.qwen[0])),
                     keys=experiment.key_array([*rows, dev]),
                     text_sha256=np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in [*rows, dev]]))
            source = {"nested_cv_complete": True, "environment": experiment.environment(),
                      **experiment.cache_identity(qwen, nli), "config_sha256": sha256(config),
                      "split_sha256": sha256(split), "split_path": str(split),
                      "all_labeled_sha256": experiment.dataset_hash(rows),
                      "training_pool_sha256": experiment.dataset_hash(rows[:-1]),
                      "recipe": experiment.RECIPE,
                      "selected": {"family": "qwen_word_nli", "C": .1, "balanced": True,
                                   "thresholds": [.7] * 14}}
            selection = root / "report.json"
            selection.write_text(json.dumps(source))
            output = root / "finalized"
            command = [sys.executable, "-m", "semeval_framing.nli_fusion_experiment",
                       "--config", str(config), "--embeddings", str(qwen), "--nli-features", str(nli),
                       "--selection", str(selection), "--output", str(output), "--finalize", "--threads", "1"]
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            code = """
import json,sys,joblib,numpy as np
from pathlib import Path
from semeval_framing.nli_fusion_experiment import read_participants,load_embeddings,load_nli
root=Path(sys.argv[1]); config=json.loads((root/'config.json').read_text())
rows=read_participants(config['development']['participants'],config['development']['articles'])
model=joblib.load(root/'finalized/models.joblib')
assert type(model['blocks']).__module__=='semeval_framing.nli_fusion_experiment'
x=model['blocks'].transform(rows,load_embeddings(root/'qwen.npz',rows),load_nli(root/'features.npz',rows))
p=model['classifier'].predict_proba(x)
with np.load(root/'finalized/predictions.npz') as stored:
 np.testing.assert_allclose(p,stored['probabilities'],rtol=0,atol=2e-15)
 np.testing.assert_array_equal(p>=np.asarray(model['selected']['thresholds']),stored['predictions'])
"""
            result = subprocess.run([sys.executable, "-c", code, str(root)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
