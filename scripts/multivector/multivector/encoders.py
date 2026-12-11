import importlib
import json
import string
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass
class EncodedDocument:
    vectors: np.ndarray
    attention_scores: np.ndarray | None = None
    visual_mask: np.ndarray | None = None

    def __post_init__(self):
        self.vectors = np.asarray(self.vectors, dtype=np.float32)
        if (
            self.vectors.ndim != 2
            or self.vectors.shape[0] == 0
            or self.vectors.shape[1] != 128
        ):
            raise ValueError(
                "Encoded document must contain a nonempty N x 128 vector matrix"
            )
        if not np.isfinite(self.vectors).all():
            raise ValueError("Encoded document contains nonfinite vectors")
        if self.attention_scores is not None:
            self.attention_scores = np.asarray(self.attention_scores, dtype=np.float32)
            if (
                self.attention_scores.shape != (len(self.vectors),)
                or not np.isfinite(self.attention_scores).all()
            ):
                raise ValueError(
                    "Attention scores must be a finite vector matching document length"
                )
        if self.visual_mask is not None:
            self.visual_mask = np.asarray(self.visual_mask, dtype=bool)
            if self.visual_mask.shape != (len(self.vectors),):
                raise ValueError("Visual mask must match document length")


class ModelEncoder:
    def __init__(
        self, model, model_path, device="cpu", revision=None, attention_layers=None
    ):
        if model not in {"colbert", "colpali", "colqwen2"}:
            raise ValueError("Model must be colbert, colpali, or colqwen2")
        self.model = model
        self.model_path = Path(model_path).expanduser().resolve()
        self.device = str(device)
        self.revision = revision
        self.attention_layers = (
            None if attention_layers is None else tuple(attention_layers)
        )
        if self.attention_layers is not None:
            if not self.attention_layers or any(
                not isinstance(index, int) or isinstance(index, bool) or index < 0
                for index in self.attention_layers
            ):
                raise ValueError("Attention layers must be nonnegative integer indices")
            if len(set(self.attention_layers)) != len(self.attention_layers):
                raise ValueError("Attention layer indices must be unique")
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._skiplist = set()
        self._torch = None

    def _processor_options(self):
        if self.model != "colqwen2":
            return {}
        config = json.loads((self.model_path / "preprocessor_config.json").read_text())
        lower = config.get("min_pixels", config.get("size", {}).get("shortest_edge"))
        upper = config.get("max_pixels", config.get("size", {}).get("longest_edge"))
        if (
            not isinstance(lower, int)
            or not isinstance(upper, int)
            or lower <= 0
            or upper < lower
        ):
            raise ValueError(
                "ColQwen2 processor must specify valid local min_pixels and max_pixels"
            )
        return {"size": {"shortest_edge": lower, "longest_edge": upper}}

    def _load(self):
        if self._torch is None:
            self._torch = importlib.import_module("torch")
        if self._model is not None:
            return
        if (
            not self.model_path.is_dir()
            or not (self.model_path / "config.json").is_file()
        ):
            raise FileNotFoundError(
                f"Local model directory with config.json is required: {self.model_path}"
            )
        if self.model == "colbert":
            self._load_colbert()
            return
        models = importlib.import_module("colpali_engine.models")
        model_class = models.ColPali if self.model == "colpali" else models.ColQwen2
        processor_class = (
            models.ColPaliProcessor
            if self.model == "colpali"
            else models.ColQwen2Processor
        )
        dtype = (
            self._torch.bfloat16
            if self.device.startswith("cuda")
            else self._torch.float32
        )
        loaded, info = model_class.from_pretrained(
            str(self.model_path),
            torch_dtype=dtype,
            device_map=self.device,
            local_files_only=True,
            output_loading_info=True,
        )
        problems = {
            key: info.get(key)
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
            if info.get(key)
        }
        if problems:
            raise RuntimeError(
                f"Local model checkpoint did not load exactly: {problems}"
            )
        processor = processor_class.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            **self._processor_options(),
        )
        self._model = loaded.eval()
        self._processor = processor

    def _load_colbert(self):
        transformers = importlib.import_module("transformers")
        configuration = importlib.import_module("colbert.infra").ColBERTConfig
        factory = importlib.import_module("colbert.modeling.hf_colbert").class_factory
        path = str(self.model_path)
        local_config = json.loads((self.model_path / "config.json").read_text())
        if local_config.get("model_type") != "bert" or local_config.get("auto_map"):
            raise ValueError(
                "This ColBERT encoder requires the local BERT-based ColBERTv2 checkpoint"
            )
        config = configuration.from_existing(
            configuration.load_from_checkpoint(path),
            configuration(
                checkpoint=path,
                model_name=path,
                doc_maxlen=512,
                query_maxlen=32,
                dim=128,
            ),
        )
        model = factory(path).from_pretrained(path, colbert_config=config)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            path, local_files_only=True
        )
        skiplist = set()
        if config.mask_punctuation:
            for character in string.punctuation:
                skiplist.add(character)
                skiplist.add(tokenizer.encode(character, add_special_tokens=False)[0])
        self._model = model.to(self.device).eval()
        self._tokenizer = tokenizer
        self._skiplist = skiplist

    def _texts(self, values):
        if isinstance(values, (str, bytes)):
            raise ValueError("Texts must be a sequence of nonempty strings")
        result = list(values)
        if any(not isinstance(value, str) or not value.strip() for value in result):
            raise ValueError("Each text must be a nonempty string")
        return result

    def _array(self, values):
        result = values.detach().to(device="cpu", dtype=self._torch.float32).numpy()
        if (
            result.ndim != 2
            or len(result) == 0
            or result.shape[1] != 128
            or not np.isfinite(result).all()
        ):
            raise ValueError(
                "Model produced an invalid or empty 128-dimensional embedding"
            )
        return result

    def _colbert_batch(self, texts, query):
        torch = self._torch
        tokenizer = self._tokenizer
        tokens = tokenizer(
            texts,
            padding="max_length" if query else "longest",
            truncation=True,
            return_tensors="pt",
            max_length=31 if query else 511,
        )
        marker = tokenizer.convert_tokens_to_ids("[unused0]" if query else "[unused1]")
        ids = tokens["input_ids"]
        mask = tokens["attention_mask"]
        prefix = torch.full((len(texts), 1), marker, dtype=ids.dtype, device=ids.device)
        ids = torch.cat((ids[:, :1], prefix, ids[:, 1:]), dim=1)
        mask = torch.cat((mask[:, :1], torch.ones_like(prefix), mask[:, 1:]), dim=1)
        if query:
            ids[ids == tokenizer.pad_token_id] = tokenizer.mask_token_id
        valid = ids != tokenizer.pad_token_id
        if not query:
            for token in self._skiplist:
                if isinstance(token, int):
                    valid &= ids != token
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        with torch.inference_mode():
            hidden = self._model.LM(ids, attention_mask=mask)[0]
            vectors = self._model.linear(hidden)
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=-1)
        return [
            self._array(vector[keep.to(vector.device)])
            for vector, keep in zip(vectors, valid)
        ]

    def encode_queries(self, texts: Sequence[str]) -> list[np.ndarray]:
        texts = self._texts(texts)
        if not texts:
            return []
        self._load()
        if self.model == "colbert":
            return [
                vectors
                for start in range(0, len(texts), 32)
                for vectors in self._colbert_batch(texts[start : start + 32], True)
            ]
        encoded = []
        for text in texts:
            batch = self._processor.process_queries([text]).to(self.device)
            with self._torch.inference_mode():
                values = self._model(**batch)
            valid = batch["attention_mask"][0].bool()
            encoded.append(self._array(values[0][valid]))
        return encoded

    def _layers(self):
        if self.model == "colpali":
            backbone = self._model.model.language_model
        else:
            backbone = self._model.language_model
        layers = backbone.layers
        selected = self.attention_layers
        if selected is None:
            selected = (
                tuple(range(11, 15))
                if self.model == "colpali"
                else tuple(range(18, 24))
            )
        if any(index >= len(layers) for index in selected):
            raise ValueError(
                f"Attention layer index exceeds the {len(layers)}-layer backbone"
            )
        return [layers[index].self_attn for index in selected]

    @contextmanager
    def _capture_attention(self, visual):
        torch = self._torch
        positions = torch.nonzero(visual[0], as_tuple=False).flatten()
        if positions.numel() == 0:
            raise ValueError("Attention pruning requires actual visual patch tokens")
        modules = self._layers()
        scores = []
        handles = []
        configs = {}

        def capture(module, args, output):
            if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
                raise RuntimeError(
                    "The selected attention layer did not expose real attention weights"
                )
            weights = output[1]
            if (
                weights.ndim != 4
                or weights.shape[0] != 1
                or weights.shape[-1] != visual.shape[1]
                or weights.shape[-2] != visual.shape[1]
            ):
                raise ValueError(
                    "Attention shape does not match visual token positions"
                )
            patch_weights = (
                weights[0].index_select(-2, positions).index_select(-1, positions)
            )
            values = patch_weights.float().sum(dim=-2).mean(dim=0)
            reduced = torch.zeros(
                visual.shape[1], dtype=torch.float32, device=values.device
            )
            reduced[positions] = values
            scores.append(reduced.detach().cpu().numpy())

        try:
            for module in modules:
                config = module.config
                if id(config) not in configs:
                    configs[id(config)] = (config, config._attn_implementation)
                    config._attn_implementation = "eager"
                handles.append(module.register_forward_hook(capture))
            yield scores
            if len(scores) != len(modules):
                raise RuntimeError("Not all requested attention layers produced scores")
        finally:
            for handle in handles:
                handle.remove()
            for config, implementation in configs.values():
                config._attn_implementation = implementation

    def encode_documents(
        self, records: Sequence[Mapping[str, Any]], attention=False
    ) -> list[EncodedDocument]:
        records = list(records)
        if not records:
            return []
        if attention and self.model == "colbert":
            raise ValueError(
                "SAP attention pruning is supported only for visual document encoders"
            )
        if any(not isinstance(record, Mapping) for record in records):
            raise ValueError("Document records must be mappings")
        if self.model == "colbert":
            texts = self._texts([record.get("text") for record in records])
            self._load()
            return [
                EncodedDocument(vectors)
                for start in range(0, len(texts), 8)
                for vectors in self._colbert_batch(texts[start : start + 8], False)
            ]
        paths = []
        for record in records:
            raw = record.get("image_path")
            if not isinstance(raw, (str, Path)) or not str(raw):
                raise ValueError("Visual documents require a local image_path")
            path = Path(raw).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append(path)
        self._load()
        Image = importlib.import_module("PIL.Image")
        result = []
        for path in paths:
            with Image.open(path) as source:
                image = source.convert("RGB")
            try:
                batch = self._processor.process_images([image]).to(self.device)
            finally:
                image.close()
            valid = batch["attention_mask"][0].bool()
            config = self._model.config
            token = (
                config.image_token_index
                if self.model == "colpali"
                else config.image_token_id
            )
            visual = (batch["input_ids"] == token) & batch["attention_mask"].bool()
            if attention:
                with self._capture_attention(visual) as scores:
                    with self._torch.inference_mode():
                        values = self._model(
                            **batch, output_attentions=False, use_cache=False
                        )
                attention_scores = np.stack(scores).mean(axis=0)[
                    valid.detach().cpu().numpy()
                ]
            else:
                with self._torch.inference_mode():
                    values = self._model(**batch)
                attention_scores = None
            result.append(
                EncodedDocument(
                    vectors=self._array(values[0][valid]),
                    attention_scores=attention_scores,
                    visual_mask=visual[0][valid].detach().cpu().numpy(),
                )
            )
        return result
