import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from semeval_framing.development import PredictionInput
from semeval_framing.labels import FRAME_LABELS
from semeval_framing.nli_features import (
    atomic_npz, canonical_logits, derive_features, keys_and_hashes, load_hypotheses,
    read_source_text, sha256, source_text_hash, tokenize_pairs, validate_cache,
    validate_hypothesis_lengths, verify_nli_mapping,
)
from semeval_framing.november_experiment import GoldParagraph


class NliFeaturesTests(unittest.TestCase):
    def test_explicit_reordered_nli_mapping_is_canonicalized(self):
        config = SimpleNamespace(num_labels=3,
            id2label={"0": "CONTRADICTION", "1": "entailment", "2": "neutral"},
            label2id={"CONTRADICTION": 0, "entailment": 1, "neutral": 2})
        mapping = verify_nli_mapping(config)
        np.testing.assert_array_equal(canonical_logits([[10, 20, 30]], mapping), [[20, 30, 10]])
        config.id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        with self.assertRaisesRegex(ValueError, "explicitly"):
            verify_nli_mapping(config)

    def test_inconsistent_reverse_label_mapping_is_rejected(self):
        config = SimpleNamespace(num_labels=3,
            id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
            label2id={"entailment": 2, "neutral": 1, "contradiction": 0})
        with self.assertRaisesRegex(ValueError, "contradicts"):
            verify_nli_mapping(config)

    def test_hypotheses_require_exact_label_order_and_one_nonempty_text_each(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hypotheses.json"
            entries = [{"label": label, "hypothesis": f"This paragraph discusses {label}."}
                       for label in FRAME_LABELS]
            path.write_text(json.dumps({"hypotheses": entries}), encoding="utf-8")
            hypotheses, _ = load_hypotheses(path)
            self.assertEqual(len(hypotheses), 14)
            entries[0], entries[1] = entries[1], entries[0]
            path.write_text(json.dumps({"hypotheses": entries}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "in that order"):
                load_hypotheses(path)

    def test_features_are_raw_margin_and_neutral_does_not_change_binary_score(self):
        logits = np.zeros((2, 14, 3), dtype=np.float32)
        logits[0, :, 0] = 4
        logits[0, :, 2] = 1
        logits[1, :, 0] = -2
        logits[1, :, 2] = 2
        features, scores = derive_features(logits)
        np.testing.assert_array_equal(features, np.asarray([[3] * 14, [-4] * 14]))
        self.assertAlmostEqual(float(scores[0, 0]), 1 / (1 + np.exp(-3)), places=6)
        logits[:, :, 1] = 100
        second_features, second_scores = derive_features(logits)
        np.testing.assert_array_equal(features, second_features)
        np.testing.assert_array_equal(scores, second_scores)

    def test_source_data_identity_is_independent_of_gold_labels(self):
        first = GoldParagraph("a.txt", 0, 3, "abc", ("Political",))
        second = GoldParagraph("a.txt", 0, 3, "abc", ("Economic",))
        changed = GoldParagraph("a.txt", 0, 3, "xyz", ("Political",))
        self.assertEqual(source_text_hash([first]), source_text_hash([second]))
        self.assertNotEqual(source_text_hash([first]), source_text_hash([changed]))

    def test_text_source_never_parses_label_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_bytes(b"abc")
            path = root / "annotations.tsv"
            source = {"annotations": str(path), "articles": str(root), "with_paragraphs": True}
            path.write_text("a.txt\t0\t3\tPolitical\tabc\n", encoding="utf-8")
            first = read_source_text(source)
            path.write_text("a.txt\t0\t3\tintentionally invalid gold\tabc\n", encoding="utf-8")
            self.assertEqual(first, read_source_text(source))
            self.assertIsInstance(first[0], PredictionInput)
            self.assertFalse(hasattr(first[0], "labels"))

    def test_cache_verifies_text_and_rejects_normalized_or_stale_features(self):
        rows = [PredictionInput("a.txt", 0, 3, "abc")]
        keys, hashes = keys_and_hashes(rows)
        logits = np.zeros((1, 14, 3), dtype=np.float32)
        logits[:, :, 0] = 3
        features, scores = derive_features(logits)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.npz"
            atomic_npz(path, logits=logits, features=features, scores=scores, keys=keys, text_sha256=hashes)
            validate_cache(path, rows, sha256(path))
            with self.assertRaisesRegex(ValueError, "text hashes"):
                validate_cache(path, [PredictionInput("a.txt", 0, 3, "xyz")], sha256(path))
            atomic_npz(path, logits=logits, features=features / 3, scores=scores, keys=keys, text_sha256=hashes)
            with self.assertRaisesRegex(ValueError, "margins"):
                validate_cache(path, rows, sha256(path))


@unittest.skipUnless(find_spec("torch") and find_spec("transformers") and find_spec("tokenizers"),
                     "Pair-tokenization integration requires the DeBERTa environment")
class PairTokenizationTests(unittest.TestCase):
    def test_only_first_truncation_preserves_hypothesis_and_dynamic_padding(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3,
                                      "premise": 4, "frame": 5, "hypothesis": 6}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        backend.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                                                     special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                            cls_token="[CLS]", sep_token="[SEP]")
        validate_hypothesis_lengths(tokenizer, ["frame hypothesis"], 10)
        encoded = tokenize_pairs(tokenizer, ["premise " * 20, "premise"], ["frame hypothesis"] * 2, 10)
        self.assertEqual(tuple(encoded["input_ids"].shape), (2, 10))
        self.assertEqual(encoded["attention_mask"].sum(1).tolist(), [10, 6])
        for row in range(2):
            ids = encoded["input_ids"][row].tolist()
            second = [token for token, sequence in zip(ids, encoded.sequence_ids(row)) if sequence == 1]
            self.assertEqual(second, [5, 6])
        with self.assertRaisesRegex(ValueError, "no room"):
            validate_hypothesis_lengths(tokenizer, ["frame hypothesis " * 5], 10)


if __name__ == "__main__":
    unittest.main()
