from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from semeval_framing.deberta_experiment import Recipe, cache_identity
from semeval_framing.development import PredictionInput
from semeval_framing.embedding_experiment import dataset_hash, folds_for, key_array
from semeval_framing.hybrid_experiment import (
    apply_policy, gold_matrix, oof_scores, qwen_runtime, validate_qwen_cache,
)
from semeval_framing.labels import FRAME_LABELS
from semeval_framing.november_experiment import GoldParagraph, document_groups, save_json, sha256
from semeval_framing.transformer_finalize import run


class TransformerFinalizeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.train = [GoldParagraph(f"doc{i}", 0, 10, f"paragraph {i}",
                                    (FRAME_LABELS[0],) if i % 2 else ()) for i in range(6)]
        self.holdout = [GoldParagraph("hold0", 0, 10, "holdout zero", (FRAME_LABELS[0],)),
                        GoldParagraph("hold1", 0, 10, "holdout one", ())]
        self.all_rows = [*self.train, *self.holdout]
        self.dev = [PredictionInput("dev0", 0, 10, "unlabeled zero"), PredictionInput("dev1", 0, 10, "unlabeled one")]
        self.groups = document_groups(self.all_rows)
        self.config_path, self.split_path = self.root / "config.json", self.root / "split.json"
        self.config = {"scorer": str(Path(__file__).parent / "fixtures/synthetic_scorer.py"),
                       "main": {"synthetic": True}, "development": {"participants": "unused", "articles": "unused"}}
        save_json(self.config_path, self.config)
        save_json(self.split_path, {"validation_documents": [row.document_id for row in self.holdout]})
        self.recipe = Recipe(max_length=128, epochs=2)
        self.runtime = {"python": "test", "torch": "test"}
        self.model_identity = {"model.safetensors": "base-hash"}
        self.manifest = {"config_sha256": sha256(self.config_path), "split_sha256": sha256(self.split_path),
                         "all_labeled_sha256": dataset_hash(self.all_rows), "training_pool_sha256": dataset_hash(self.train),
                         "recipe": asdict(self.recipe), "base_model_files_sha256": self.model_identity,
                         "device": "cuda", "runtime_versions": self.runtime}
        self.d_directory = self.root / "deberta"
        self.d_directory.mkdir()
        save_json(self.d_directory / "experiment_manifest.json", self.manifest)
        pool = np.empty((len(self.train), 14), dtype=np.float32)
        for number, (tr, ev) in enumerate(folds_for(self.train, self.groups)):
            pool[ev] = .2 + number * .1
            self.write_fit(self.d_directory / f"outer{number}-fit", [self.train[i] for i in tr],
                           [self.train[i] for i in ev], pool[ev])
        np.savez(self.d_directory / "pool-oof.npz", probabilities=pool,
                 labels=gold_matrix(self.train), keys=key_array(self.train))
        self.dt = [.62] * 14
        self.d_selected = {"thresholds": self.dt, "global_threshold": .625, "label_shrinkage": .25,
                           "micro_f1": .4, "macro_f1": .3}
        save_json(self.d_directory / "pool-selection.json", {"selected": self.d_selected})
        save_json(self.d_directory / "report.json", {"nested_cv_complete": True})
        self.d_selection = self.d_directory / "selection.json"
        save_json(self.d_selection, {**self.manifest, "nested_cv_complete": True, "selected": self.d_selected,
                                    "nested_report_sha256": sha256(self.d_directory / "report.json")})
        self.embeddings = self.root / "embeddings.npz"
        rows = [*self.all_rows, *self.dev]
        keys = key_array(rows)
        hashes = np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in rows])
        np.savez(self.embeddings, embeddings=np.eye(len(rows)), keys=keys, text_sha256=hashes)
        save_json(self.embeddings.with_suffix(".json"), {
            "model": "qwen3-embedding:4b", "model_digest": "digest", "instruction": "Classify frames",
            "config_sha256": sha256(self.config_path), "complete": True, "rows": len(rows),
            "expected_rows": len(rows), "dimensions": len(rows),
            "keys_sha256": hashlib.sha256(json.dumps(keys.tolist()).encode()).hexdigest(),
            "texts_sha256": hashlib.sha256(json.dumps(hashes.tolist()).encode()).hexdigest()})

    def write_fit(self, directory, training, evaluation, scores, save_model=False):
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "predictions.npz", probabilities=scores, keys=key_array(evaluation),
                 text_sha256=np.asarray([hashlib.sha256(r.text.encode()).hexdigest() for r in evaluation]))
        report = {"identity": cache_identity(training, evaluation, self.recipe, self.model_identity,
                                               "cuda", runtime=self.runtime),
                  "complete": True, "seconds": .01, "predictions_sha256": sha256(directory / "predictions.npz")}
        save_json(directory / "fit_report.json", report)
        if save_model:
            model = directory / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").write_bytes(b"mock-only-no-real-model")
        return report

    def fake_fit(self, training, evaluation, recipe, model_path, model_identity, output, device, save_model=False):
        self.assertEqual(recipe, self.recipe)
        self.assertEqual(model_identity, self.model_identity)
        scores = np.full((len(evaluation), 14), .55, dtype=np.float32)
        scores[:, 0] = .7
        report = self.write_fit(output, training, evaluation, scores, save_model)
        return scores, report

    def mocks(self):
        stack = ExitStack()
        stack.enter_context(patch("semeval_framing.transformer_finalize.deberta.load_training",
                                 return_value=(self.config, self.all_rows, self.train, self.groups, len(self.holdout))))
        stack.enter_context(patch("semeval_framing.transformer_finalize.read_gold", return_value=(self.all_rows, {})))
        stack.enter_context(patch("semeval_framing.transformer_finalize.read_participants", return_value=self.dev))
        stack.enter_context(patch("semeval_framing.transformer_finalize.deberta.runtime_versions", return_value=self.runtime))
        stack.enter_context(patch("semeval_framing.transformer_finalize.deberta.resolve_model",
                                 return_value=(self.root / "model", self.model_identity)))
        trainer = stack.enter_context(patch("semeval_framing.transformer_finalize.deberta.fit_predict", side_effect=self.fake_fit))
        # A finalizer must never revisit threshold/gate selection.
        stack.enter_context(patch("semeval_framing.hybrid_experiment.select_policy", side_effect=AssertionError("retuning forbidden")))
        return stack, trainer

    def make_hybrid(self, policy):
        directory = self.root / "hybrid"
        directory.mkdir(exist_ok=True)
        _, qwen = validate_qwen_cache(self.embeddings, self.all_rows, self.config_path)
        _, proof = oof_scores(self.d_directory, "pool", self.train, self.groups, self.manifest)
        np.savez(directory / "pool-qwen-oof.npz", probabilities=np.full((len(self.train), 14), .4),
                 labels=gold_matrix(self.train), keys=key_array(self.train))
        save_json(directory / "report.json", {"nested_cv_complete": True})
        selection = {"protocol_version": 1, "parameters_locked": True, "nested_cv_complete": True,
                     "deberta_source": self.manifest, "deberta_directory": str(self.d_directory),
                     "deberta_manifest_sha256": sha256(self.d_directory / "experiment_manifest.json"),
                     "qwen": qwen, "qwen_runtime": qwen_runtime(),
                     # Deliberately differs from today's search constant: must use this frozen recipe.
                     "qwen_parameters": {"family": "rbf", "C": 7.0, "balanced": False, "gamma": "scale"},
                     "selected": {"deberta": self.d_selected, "qwen": {"thresholds": [.73] * 14},
                                  "gate": {"policy": policy}}, "pool_deberta_source_proof": proof,
                     "pool_qwen_oof_sha256": sha256(directory / "pool-qwen-oof.npz"),
                     "nested_report_sha256": sha256(directory / "report.json")}
        save_json(directory / "selection.json", selection)
        return directory / "selection.json"

    def test_locked_holdout_has_no_zip_no_retuning_and_repeat_does_not_train(self):
        stack, trainer = self.mocks()
        with stack:
            output = self.root / "holdout-result"
            report = run("deberta", self.config_path, self.split_path, self.d_selection, "unused", output, holdout_only=True)
            self.assertEqual(trainer.call_count, 1)
            self.assertEqual(trainer.call_args.args[0], self.train)
            self.assertEqual(trainer.call_args.args[1], self.holdout)
            self.assertFalse(trainer.call_args.kwargs["save_model"])
            self.assertFalse(report["parameters_retuned"])
            self.assertEqual(report["identity"]["deberta_thresholds"], self.dt)
            self.assertFalse(list(output.rglob("*.zip")))
            with np.load(output / "predictions.npz", allow_pickle=False) as cache:
                np.testing.assert_array_equal(cache["predictions"], cache["deberta_scores"] >= self.dt)
                np.testing.assert_array_equal(cache["labels"], gold_matrix(self.holdout))
            repeated = run("deberta", self.config_path, self.split_path, self.d_selection, "unused", output, holdout_only=True)
            self.assertEqual(report, repeated)
            self.assertEqual(trainer.call_count, 1)
            (output / "holdout_predictions.tsv").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                run("deberta", self.config_path, self.split_path, self.d_selection, "unused", output, holdout_only=True)

    def test_hybrid_dev_uses_frozen_c_thresholds_and_policy_and_saves_models(self):
        for index, policy in enumerate(({"kind": "gate", "margin": .1}, {"kind": "pure_qwen"}, {"kind": "gate", "margin": 0.0})):
            with self.subTest(policy=policy):
                selection = self.make_hybrid(policy)
                stack, trainer = self.mocks()
                with stack:
                    output = self.root / f"dev-result-{index}"
                    report = run("hybrid", self.config_path, self.split_path, selection, "unused", output,
                                 embeddings_path=self.embeddings)
                    self.assertEqual(trainer.call_args.args[0], self.all_rows)
                    self.assertTrue(trainer.call_args.kwargs["save_model"])
                    self.assertTrue((output / "submission_EN_dev.zip").exists())
                    self.assertIsNone(report["holdout"])
                    bundle = joblib.load(output / "qwen_model.joblib")
                    self.assertEqual(bundle["model"].c, 7.0)
                    self.assertFalse(bundle["model"].balanced)
                    self.assertEqual(bundle["thresholds"], [.73] * 14)
                    self.assertEqual(bundle["model"].__class__.__module__, "semeval_framing.frozen_rbf")
                    with np.load(output / "predictions.npz", allow_pickle=False) as cache:
                        expected, routed = apply_policy(cache["deberta_scores"], cache["qwen_scores"], self.dt, [.73] * 14, policy)
                        np.testing.assert_array_equal(cache["predictions"], expected)
                        np.testing.assert_array_equal(cache["routed"], routed)
                        self.assertNotIn("labels", cache.files)
                    self.assertTrue((output / "deberta-fit" / "model" / "model.safetensors").exists())

    def test_changed_config_split_runtime_base_model_stop_before_training(self):
        stack, trainer = self.mocks()
        with stack:
            for path in (self.config_path, self.split_path):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "configuration/split/data"):
                    run("deberta", self.config_path, self.split_path, self.d_selection, "unused", self.root / "bad")
                path.write_bytes(original)
            with patch("semeval_framing.transformer_finalize.deberta.runtime_versions", return_value={"python": "changed"}):
                with self.assertRaisesRegex(ValueError, "runtime changed"):
                    run("deberta", self.config_path, self.split_path, self.d_selection, "unused", self.root / "bad")
            with patch("semeval_framing.transformer_finalize.deberta.resolve_model", return_value=(self.root, {"model": "changed"})):
                with self.assertRaisesRegex(ValueError, "weights/tokenizer changed"):
                    run("deberta", self.config_path, self.split_path, self.d_selection, "unused", self.root / "bad")
            changed_rows = [GoldParagraph(self.train[0].document_id, 0, 10, self.train[0].text, (FRAME_LABELS[2],)), *self.all_rows[1:]]
            with patch("semeval_framing.transformer_finalize.deberta.load_training",
                       return_value=(self.config, changed_rows, self.train, self.groups, len(self.holdout))):
                with self.assertRaisesRegex(ValueError, "configuration/split/data"):
                    run("deberta", self.config_path, self.split_path, self.d_selection, "unused", self.root / "bad")
            self.assertEqual(trainer.call_count, 0)

    def test_changed_qwen_manifest_or_nested_report_stop_before_training(self):
        selection = self.make_hybrid({"kind": "gate", "margin": .1})
        stack, trainer = self.mocks()
        with stack:
            manifest_path = self.embeddings.with_suffix(".json")
            original = manifest_path.read_bytes()
            value = json.loads(original)
            value["instruction"] = "different instruction"
            save_json(manifest_path, value)
            with self.assertRaisesRegex(ValueError, "encoder recipe changed"):
                run("hybrid", self.config_path, self.split_path, selection, "unused", self.root / "bad", embeddings_path=self.embeddings)
            manifest_path.write_bytes(original)
            (selection.parent / "report.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Nested report changed"):
                run("hybrid", self.config_path, self.split_path, selection, "unused", self.root / "bad", embeddings_path=self.embeddings)
            self.assertEqual(trainer.call_count, 0)


if __name__ == "__main__":
    unittest.main()
