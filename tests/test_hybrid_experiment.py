import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from semeval_framing.deberta_experiment import text_hash
from semeval_framing.embedding_experiment import dataset_hash, folds_for, key_array, score_matrix
from semeval_framing.hybrid_experiment import (
    apply_policy, choose_policy, fallback_statistics, fit_scores, gold_matrix, oof_scores,
    run, score_cache, select_policy, validate_qwen_cache,
)
from semeval_framing.labels import FRAME_LABELS
from semeval_framing.november_experiment import GoldParagraph, save_json, sha256


class HybridExperimentTests(unittest.TestCase):
    def setUp(self):
        self.rows = [GoldParagraph(f"doc{i}", 0, 10, f"paragraph {i}",
                                   (FRAME_LABELS[0],) if i % 2 else ()) for i in range(9)]
        self.groups = {row.document_id: row.document_id for row in self.rows}
        self.source = {"recipe": {"seed": 42, "master_parameter_dtype": "float32"},
                       "base_model_files_sha256": {"model.safetensors": "base-hash"},
                       "device": "cuda", "runtime_versions": {"torch": "test-version"}}

    def write_fit(self, directory, training, evaluation, scores):
        directory.mkdir(parents=True)
        # Reverse rows deliberately: callers must align keys rather than trust position.
        np.savez(directory / "predictions.npz", probabilities=scores[::-1], keys=key_array(evaluation[::-1]),
                 text_sha256=np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in evaluation[::-1]]))
        identity = {"training_sha256": dataset_hash(training), "evaluation_text_sha256": text_hash(evaluation),
                    **self.source, "label_order": list(FRAME_LABELS)}
        save_json(directory / "fit_report.json", {"identity": identity, "complete": True,
                                                 "predictions_sha256": sha256(directory / "predictions.npz")})

    def test_strict_gate_uses_deberta_distance_and_rederives_none(self):
        d = np.full((2, 14), 0.1)
        q = np.full((2, 14), 0.9)
        d[0, :2] = [0.5, 0.55]
        dt, qt = np.full(14, 0.5), np.full(14, 0.95)
        zero, routed_zero = apply_policy(d, q, dt, qt, {"kind": "gate", "margin": 0.0})
        np.testing.assert_array_equal(zero, d >= dt)
        self.assertFalse(routed_zero.any())
        pred, routed = apply_policy(d, q, dt, qt, {"kind": "gate", "margin": 0.025})
        self.assertTrue(routed[0, 0])
        self.assertFalse(routed[0, 1])
        self.assertFalse(pred[0, 0])
        self.assertTrue(pred[0, 1])
        # Q probability .9 is much larger than D but is below Q's own threshold.
        pure_q, all_routed = apply_policy(d, q, dt, qt, {"kind": "pure_qwen"})
        self.assertFalse(pure_q.any())
        self.assertTrue(all_routed.all())
        self.assertEqual(score_matrix(np.zeros_like(pred), pure_q, detailed=True)["per_label"]["None"]["tp"], 2)
        stats = fallback_statistics(routed, pred, zero)
        self.assertEqual(stats["routed_to_qwen"], 1)
        self.assertEqual(stats["changed_decisions_vs_deberta"], 1)

    def test_exact_boundary_is_not_routed(self):
        # 0 - the same threshold literal produces exactly the tested margin.
        d, q = np.zeros((1, 14)), np.ones((1, 14))
        dt, qt = np.full(14, 0.1), np.full(14, 0.5)
        pred, routed = apply_policy(d, q, dt, qt, {"kind": "gate", "margin": 0.1})
        self.assertFalse(routed.any())
        self.assertFalse(pred.any())

    def test_policy_selection_respects_micro_budget_then_macro(self):
        candidates = [{"micro_f1": micro, "macro_f1": macro,
                       "policy": {"kind": "gate", "margin": margin},
                       "fallback": {"routed_to_qwen": routed}}
                      for micro, macro, margin, routed in ((.5, .4, 0, 0), (.495, .45, .05, 2),
                                                          (.494, .6, .1, 10), (.495, .45, .15, 5))]
        self.assertIs(choose_policy(candidates), candidates[1])

    def test_score_cache_aligns_and_rejects_labels_and_invalid_values(self):
        rows = self.rows[:2]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "oof.npz"
            scores = np.vstack((np.full(14, .2), np.full(14, .8)))
            np.savez(path, probabilities=scores[::-1], labels=gold_matrix(rows)[::-1], keys=key_array(rows[::-1]))
            np.testing.assert_array_equal(score_cache(path, rows, require_labels=True), scores)
            np.savez(path, probabilities=scores, labels=np.zeros_like(scores), keys=key_array(rows))
            with self.assertRaisesRegex(ValueError, "labels changed"):
                score_cache(path, rows, require_labels=True)
            scores[0, 0] = np.nan
            np.savez(path, probabilities=scores, keys=key_array(rows))
            with self.assertRaisesRegex(ValueError, "finite"):
                score_cache(path, rows)

    def test_fit_cache_rejects_changed_recipe_gold_runtime_text_and_file(self):
        train, evaluation = self.rows[:5], self.rows[5:]
        scores = np.full((len(evaluation), 14), .3)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "fit"
            self.write_fit(directory, train, evaluation, scores)
            actual, _ = fit_scores(directory, train, evaluation, self.source)
            np.testing.assert_array_equal(actual, scores)
            for key, changed in (("recipe", {"seed": 99}), ("runtime_versions", {"torch": "changed"})):
                with self.assertRaisesRegex(ValueError, "fit identity"):
                    fit_scores(directory, train, evaluation, {**self.source, key: changed})
            modified_training = [GoldParagraph(train[0].document_id, 0, 10, train[0].text, (FRAME_LABELS[2],)), *train[1:]]
            with self.assertRaisesRegex(ValueError, "fit identity"):
                fit_scores(directory, modified_training, evaluation, self.source)
            changed_text = [GoldParagraph(evaluation[0].document_id, 0, 10, "changed", ()), *evaluation[1:]]
            with self.assertRaisesRegex(ValueError, "fit identity"):
                fit_scores(directory, train, changed_text, self.source)
            with (directory / "predictions.npz").open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "file changed"):
                fit_scores(directory, train, evaluation, self.source)

    def test_oof_requires_exact_reconstruction_from_disjoint_fit_sources(self):
        scores = np.empty((len(self.rows), 14), dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for number, (train, evaluation) in enumerate(folds_for(self.rows, self.groups)):
                scores[evaluation] = .2 + number * .1
                self.write_fit(directory / f"outer{number}-fit", [self.rows[i] for i in train],
                               [self.rows[i] for i in evaluation], scores[evaluation])
            np.savez(directory / "pool-oof.npz", probabilities=scores,
                     keys=key_array(self.rows), labels=gold_matrix(self.rows))
            actual, proof = oof_scores(directory, "pool", self.rows, self.groups, self.source)
            np.testing.assert_array_equal(actual, scores)
            self.assertEqual(len(proof["sources"]), 3)
            scores[0, 0] += .01
            np.savez(directory / "pool-oof.npz", probabilities=scores,
                     keys=key_array(self.rows), labels=gold_matrix(self.rows))
            with self.assertRaisesRegex(ValueError, "aggregate differs"):
                oof_scores(directory, "pool", self.rows, self.groups, self.source)

    def test_selection_has_pure_models_and_only_predeclared_margins(self):
        rng = np.random.default_rng(42)
        y = gold_matrix(self.rows)
        selected = select_policy(y, rng.random(y.shape), rng.random(y.shape))
        self.assertEqual(len(selected["deberta"]["thresholds"]), 14)
        self.assertEqual(len(selected["qwen"]["thresholds"]), 14)
        self.assertEqual(len(selected["policy_candidates"]), 6)
        self.assertEqual(selected["policy_candidates"][0]["policy"], {"kind": "gate", "margin": 0.0})
        self.assertEqual(selected["policy_candidates"][-1]["policy"], {"kind": "pure_qwen"})
        self.assertFalse(selected["selection_metrics_are_unbiased"])

    def test_qwen_manifest_hashes_and_recipe_are_enforced(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config, path = directory / "config.json", directory / "embeddings.npz"
            config.write_text("{}")
            rows = self.rows[:2]
            keys = key_array(rows)
            hashes = np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in rows])
            np.savez(path, embeddings=np.eye(2), keys=keys, text_sha256=hashes)
            manifest = {"model": "qwen3-embedding:4b", "model_digest": "digest", "instruction": "Classify frames",
                        "config_sha256": sha256(config), "complete": True, "rows": 2, "expected_rows": 2, "dimensions": 2,
                        "keys_sha256": hashlib.sha256(json.dumps(keys.tolist()).encode()).hexdigest(),
                        "texts_sha256": hashlib.sha256(json.dumps(hashes.tolist()).encode()).hexdigest()}
            save_json(path.with_suffix(".json"), manifest)
            vectors, _ = validate_qwen_cache(path, rows, config)
            np.testing.assert_array_equal(vectors, np.eye(2))
            save_json(path.with_suffix(".json"), {**manifest, "texts_sha256": "bad"})
            with self.assertRaisesRegex(ValueError, "encoder manifest"):
                validate_qwen_cache(path, rows, config)

    def test_nested_run_locks_selection_and_partial_run_keeps_full_artifacts(self):
        # Small real GroupKFold/RBF run with synthetic DeBERTa caches. The local
        # fixture verifies matrices through sklearn without competition downloads.
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config_path, split_path = directory / "config.json", directory / "split.json"
            config = {"scorer": str(Path(__file__).parent / "fixtures/synthetic_scorer.py")}
            save_json(config_path, config)
            save_json(split_path, {})
            source_directory = directory / "deberta"
            source_directory.mkdir()
            source = {**self.source, "config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
                      "all_labeled_sha256": dataset_hash(self.rows), "training_pool_sha256": dataset_hash(self.rows)}
            save_json(source_directory / "experiment_manifest.json", source)
            y = gold_matrix(self.rows)
            pool = np.empty(y.shape, dtype=np.float32)
            for outer, (tr, ev) in enumerate(folds_for(self.rows, self.groups)):
                inner_rows = [self.rows[i] for i in tr]
                inner = np.empty((len(tr), 14), dtype=np.float32)
                for number, (itr, iev) in enumerate(folds_for(inner_rows, self.groups)):
                    inner[iev] = .2 + number * .05
                    self.write_fit(source_directory / f"outer{outer}-inner{number}",
                                   [inner_rows[i] for i in itr], [inner_rows[i] for i in iev], inner[iev])
                np.savez(source_directory / f"outer{outer}-oof.npz", probabilities=inner,
                         labels=y[tr], keys=key_array(inner_rows))
                pool[ev] = .2 + outer * .1
                self.write_fit(source_directory / f"outer{outer}-fit", inner_rows,
                               [self.rows[i] for i in ev], pool[ev])
            np.savez(source_directory / "pool-oof.npz", probabilities=pool, labels=y, keys=key_array(self.rows))
            embedding_path = directory / "embeddings.npz"
            keys = key_array(self.rows)
            hashes = np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in self.rows])
            np.savez(embedding_path, embeddings=np.eye(len(self.rows)), keys=keys, text_sha256=hashes)
            save_json(embedding_path.with_suffix(".json"), {
                "model": "qwen3-embedding:4b", "model_digest": "digest", "instruction": "Classify frames",
                "config_sha256": sha256(config_path), "complete": True, "rows": len(self.rows),
                "expected_rows": len(self.rows), "dimensions": len(self.rows),
                "keys_sha256": hashlib.sha256(json.dumps(keys.tolist()).encode()).hexdigest(),
                "texts_sha256": hashlib.sha256(json.dumps(hashes.tolist()).encode()).hexdigest()})
            output = directory / "hybrid"
            with patch("semeval_framing.hybrid_experiment.load_training",
                       return_value=(config, self.rows, self.rows, self.groups, 222)):
                report = run(config_path, split_path, embedding_path, source_directory, output)
                self.assertTrue(report["nested_cv_complete"])
                self.assertEqual(set(report["nested_cv"]), {"pure_deberta", "pure_qwen_rbf", "selected_policy"})
                selection = json.loads((output / "selection.json").read_text())
                self.assertTrue(selection["parameters_locked"])
                full_hash = sha256(output / "nested_predictions.npz")
                selection_hash = sha256(output / "selection.json")
                partial = run(config_path, split_path, embedding_path, source_directory, output, outer_fold=0)
                self.assertFalse(partial["nested_cv_complete"])
                self.assertEqual(sha256(output / "nested_predictions.npz"), full_hash)
                self.assertEqual(sha256(output / "selection.json"), selection_hash)
                with np.load(output / "outer0-partial_predictions.npz", allow_pickle=False) as cache:
                    self.assertEqual(len(cache["keys"]), partial["nested_rows_evaluated"])


if __name__ == "__main__":
    unittest.main()
