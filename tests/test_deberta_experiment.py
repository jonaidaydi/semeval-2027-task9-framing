import unittest
from importlib.util import find_spec

import numpy as np

from semeval_framing.deberta_experiment import (
    EncodedDataset, MultiLabelCollator, Recipe, cache_identity, group_examples, positive_weights,
)
from semeval_framing.november_experiment import GoldParagraph


class DebertaProtocolTests(unittest.TestCase):
    def test_positive_weights_are_finite_for_missing_labels_and_capped(self):
        y = np.zeros((30, 3), dtype=int)
        y[0, 0] = 1
        y[:10, 1] = 1
        weights = positive_weights(y, 10)
        np.testing.assert_array_equal(weights, [10, 2, 10])
        self.assertTrue(np.isfinite(weights).all())

    def test_partial_accumulation_group_has_unit_total_weight(self):
        recipe = Recipe(batch_size=4, gradient_accumulation=4)
        self.assertEqual(group_examples(0, 21, recipe), 16)
        self.assertEqual(group_examples(3, 21, recipe), 16)
        self.assertEqual(group_examples(4, 21, recipe), 5)
        self.assertEqual(group_examples(5, 21, recipe), 5)
        self.assertAlmostEqual(4 / group_examples(4, 21, recipe)
                               + 1 / group_examples(5, 21, recipe), 1)

    def test_fit_cache_depends_on_training_gold_but_never_evaluation_gold(self):
        train = GoldParagraph("a", 0, 3, "abc", ("Political",))
        other_train = GoldParagraph("a", 0, 3, "abc", ())
        evaluation = GoldParagraph("b", 0, 3, "def", ("Economic",))
        other_evaluation = GoldParagraph("b", 0, 3, "def", ())
        reference = cache_identity([train], [evaluation], Recipe(), {"base": "hash"}, "cuda")
        self.assertEqual(reference, cache_identity([train], [other_evaluation], Recipe(), {"base": "hash"}, "cuda"))
        self.assertNotEqual(reference, cache_identity([other_train], [evaluation], Recipe(), {"base": "hash"}, "cuda"))


@unittest.skipUnless(find_spec("torch") and find_spec("transformers") and find_spec("tokenizers"),
                     "Dynamic-padding integration requires the DeBERTa environment")
class DynamicPaddingTests(unittest.TestCase):
    def setUp(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "word": 2}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")

    def test_padding_preserves_multilabel_float_targets_and_real_tokens(self):
        import torch

        encoding = self.tokenizer(["word " * 6, "word " * 3], truncation=True, max_length=4, padding=False)
        labels = torch.zeros((2, 14), dtype=torch.float32)
        labels[0, 3] = labels[1, 7] = 1
        dataset = EncodedDataset(encoding, labels)
        features = [dataset[0], dataset[1]]
        batch = MultiLabelCollator(self.tokenizer, 4)(features)
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 4))
        self.assertEqual(batch["labels"].dtype, torch.float32)
        torch.testing.assert_close(batch["labels"], labels)
        self.assertEqual(batch["attention_mask"].sum(dim=1).tolist(), [4, 3])
        for i, original in enumerate(features):
            self.assertEqual(batch["input_ids"][i, :len(original["input_ids"])].tolist(), original["input_ids"])
            self.assertIn("labels", original)

    def test_unlabeled_inference_padding_does_not_add_labels(self):
        encoding = self.tokenizer(["word", "word word"], padding=False)
        dataset = EncodedDataset(encoding)
        batch = MultiLabelCollator(self.tokenizer, 256)([dataset[0], dataset[1]])
        self.assertNotIn("labels", batch)
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
