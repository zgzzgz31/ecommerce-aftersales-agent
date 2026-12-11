import numpy as np
from FlagEmbedding import BGEM3FlagModel


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("BGE-M3 returned a zero-length vector")
    return vectors / norms


class BgeM3Embedder:
    name = "BAAI/bge-m3"

    def __init__(self, model_name: str, device: str, batch_size: int, max_length: int):
        self.name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.model = BGEM3FlagModel(
            model_name,
            use_fp16=device.startswith("cuda"),
            devices=device,
        )
        self.dimension = len(self.encode(["dimension probe"])[0])

    def encode(self, texts: list[str]) -> list[list[float]]:
        tokens = self.model.tokenizer(
            texts, truncation=False, padding=False, add_special_tokens=True
        )["input_ids"]
        for index, input_ids in enumerate(tokens):
            if len(input_ids) > self.max_length:
                raise ValueError(
                    f"BGE-M3 token budget exceeded at input index {index}: "
                    f"{len(input_ids)} tokens exceeds {self.max_length}"
                )
        raw = self.model.encode(
            texts,
            batch_size=self.batch_size,
            max_length=self.max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )["dense_vecs"]
        return normalize_rows(np.asarray(raw, dtype=np.float32)).tolist()
