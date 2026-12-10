import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from multivector.encoders import EncodedDocument, ModelEncoder


class TensorBatch(dict):
    def to(self, device):
        return TensorBatch({key: value.to(device) for key, value in self.items()})


class FakeProcessor:
    def process_queries(self, texts):
        return TensorBatch(
            input_ids=torch.tensor([[0, 4, 5, 6]]),
            attention_mask=torch.tensor([[0, 1, 1, 1]]),
        )

    def process_images(self, images):
        return TensorBatch(
            input_ids=torch.tensor([[7, 99, 99, 0]]),
            attention_mask=torch.tensor([[1, 1, 1, 0]]),
        )


class FakeAttention(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights
        self.config = SimpleNamespace(_attn_implementation="sdpa")

    def forward(self, hidden):
        return hidden, self.weights


class FakeVisualModel(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.config = SimpleNamespace(image_token_index=99, image_token_id=99)
        weights = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
        weights[:, :, 1, 1:3] = torch.tensor([0.2, 0.8])
        weights[:, :, 2, 1:3] = torch.tensor([0.4, 0.6])
        layers = torch.nn.ModuleList([SimpleLayer(weights), SimpleLayer(weights * 2)])
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))
        self.language_model = self.model.language_model
        self.fail = fail

    def forward(self, input_ids, attention_mask, **kwargs):
        values = torch.zeros((*input_ids.shape, 128), dtype=torch.float32)
        values[..., 0] = input_ids
        for layer in self.model.language_model.layers:
            layer.self_attn(values)
        if self.fail:
            raise RuntimeError("fixture forward failure")
        return values


class SimpleLayer(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.self_attn = FakeAttention(weights)


class FakeBertTokenizer:
    pad_token_id = 0
    mask_token_id = 103

    def __call__(self, texts, **kwargs):
        count = 31 if kwargs["padding"] == "max_length" else 5
        ids = torch.zeros((len(texts), count), dtype=torch.long)
        masks = torch.zeros_like(ids)
        ids[:, :4] = torch.tensor([101, 200, 999, 102])
        masks[:, :4] = 1
        return TensorBatch(input_ids=ids, attention_mask=masks)

    def convert_tokens_to_ids(self, value):
        return {"[unused0]": 1, "[unused1]": 2}[value]

    def encode(self, value, **kwargs):
        return [999]


class FakeBert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Identity()
        self.last_ids = None
        self.last_mask = None

    def LM(self, input_ids, attention_mask):
        if input_ids.shape[0] > getattr(self, "maximum_batch", 1000):
            raise RuntimeError("fixture model batch memory limit")
        self.last_ids = input_ids.detach().clone()
        self.last_mask = attention_mask.detach().clone()
        values = torch.zeros((*input_ids.shape, 128), dtype=torch.float32)
        values[..., 0] = 3
        values[..., 1] = 4
        return (values,)


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def visual(self, name="colpali", fail=False):
        encoder = ModelEncoder(name, self.path, attention_layers=[0, 1])
        encoder._model = FakeVisualModel(fail=fail)
        encoder._processor = FakeProcessor()
        return encoder

    def test_empty_inputs_do_not_load_model(self):
        encoder = ModelEncoder("colpali", self.path)
        with patch.object(encoder, "_load", side_effect=AssertionError("loaded")):
            self.assertEqual(encoder.encode_queries([]), [])
            self.assertEqual(encoder.encode_documents([]), [])

    def test_invalid_query_is_rejected_before_model_load(self):
        encoder = ModelEncoder("colbert", self.path)
        with self.assertRaises(ValueError):
            encoder.encode_queries(["   "])

    def test_image_query_drops_only_true_attention_padding(self):
        encoded = self.visual().encode_queries(["question"])
        self.assertEqual(encoded[0].shape, (3, 128))
        np.testing.assert_array_equal(encoded[0][:, 0], [4, 5, 6])

    def test_image_document_preserves_valid_prompt_and_visual_positions(self):
        from PIL import Image

        image_path = self.path / "page.png"
        Image.new("RGB", (8, 8)).save(image_path)
        encoded = self.visual().encode_documents([{"image_path": str(image_path)}])[0]
        self.assertEqual(encoded.vectors.shape, (3, 128))
        np.testing.assert_array_equal(encoded.visual_mask, [False, True, True])
        self.assertIsNone(encoded.attention_scores)

    def test_attention_uses_visual_to_visual_column_sums_and_layer_average(self):
        from PIL import Image

        image_path = self.path / "page.png"
        Image.new("RGB", (8, 8)).save(image_path)
        encoder = self.visual()
        encoded = encoder.encode_documents(
            [{"image_path": str(image_path)}], attention=True
        )[0]
        np.testing.assert_allclose(encoded.attention_scores, [0.0, 0.9, 2.1], atol=1e-6)
        for layer in encoder._model.model.language_model.layers:
            self.assertEqual(len(layer.self_attn._forward_hooks), 0)
            self.assertEqual(layer.self_attn.config._attn_implementation, "sdpa")

    def test_attention_hooks_and_config_are_restored_after_failed_forward(self):
        from PIL import Image

        image_path = self.path / "page.png"
        Image.new("RGB", (8, 8)).save(image_path)
        encoder = self.visual(fail=True)
        with self.assertRaises(RuntimeError):
            encoder.encode_documents([{"image_path": str(image_path)}], attention=True)
        for layer in encoder._model.model.language_model.layers:
            self.assertEqual(len(layer.self_attn._forward_hooks), 0)
            self.assertEqual(layer.self_attn.config._attn_implementation, "sdpa")

    def test_missing_visual_tokens_fail_in_attention_mode(self):
        from PIL import Image

        image_path = self.path / "page.png"
        Image.new("RGB", (8, 8)).save(image_path)
        encoder = self.visual()
        encoder._model.config.image_token_index = 88
        with self.assertRaises(ValueError):
            encoder.encode_documents([{"image_path": str(image_path)}], attention=True)

    def test_colbert_attention_rejected_before_loading(self):
        encoder = ModelEncoder("colbert", self.path)
        with self.assertRaises(ValueError):
            encoder.encode_documents([{"text": "passage"}], attention=True)

    def test_colbert_query_keeps_all_32_augmentation_positions(self):
        encoder = ModelEncoder("colbert", self.path)
        encoder._model = FakeBert()
        encoder._tokenizer = FakeBertTokenizer()
        encoder._skiplist = {999}
        vectors = encoder.encode_queries(["question"])[0]
        self.assertEqual(vectors.shape, (32, 128))
        self.assertEqual(encoder._model.last_ids[0, 1].item(), 1)
        self.assertEqual(encoder._model.last_ids[0, -1].item(), 103)
        self.assertEqual(encoder._model.last_mask[0, -1].item(), 0)
        np.testing.assert_allclose(
            vectors[:, :2], np.tile([0.6, 0.8], (32, 1)), atol=1e-6
        )

    def test_colbert_document_punctuation_mask_and_prefix(self):
        encoder = ModelEncoder("colbert", self.path)
        encoder._model = FakeBert()
        encoder._tokenizer = FakeBertTokenizer()
        encoder._skiplist = {999}
        result = encoder.encode_documents([{"text": "A sentence."}])[0]
        self.assertEqual(result.vectors.shape, (4, 128))
        self.assertEqual(encoder._model.last_ids[0, 1].item(), 2)
        self.assertIsNone(result.visual_mask)

    def test_large_document_input_is_split_into_safe_batches(self):
        encoder = ModelEncoder("colbert", self.path)
        encoder._model = FakeBert()
        encoder._model.maximum_batch = 8
        encoder._tokenizer = FakeBertTokenizer()
        encoder._skiplist = {999}
        documents = encoder.encode_documents([{"text": "A sentence."}] * 17)
        self.assertEqual(len(documents), 17)
        for document in documents:
            self.assertEqual(document.vectors.shape, (4, 128))
            np.testing.assert_allclose(
                document.vectors[:, :2], np.tile([0.6, 0.8], (4, 1)), atol=1e-6
            )

    def test_encoded_document_rejects_bad_dimension_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            EncodedDocument(np.zeros((1, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            EncodedDocument(np.full((1, 128), np.nan, dtype=np.float32))

    def test_qwen_processor_keeps_original_pixel_bounds(self):
        path = self.path / "preprocessor_config.json"
        path.write_text(json.dumps({"min_pixels": 3136, "max_pixels": 602112}))
        encoder = ModelEncoder("colqwen2", self.path)
        self.assertEqual(
            encoder._processor_options(),
            {"size": {"shortest_edge": 3136, "longest_edge": 602112}},
        )


if __name__ == "__main__":
    unittest.main()
