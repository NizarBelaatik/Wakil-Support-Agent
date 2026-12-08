"""Embedding providers.

- `hash`: deterministic hashed bag-of-words. No download, no network. Lexical only,
  so it is for tests and offline development, not for real quality numbers.
- `sentence-transformers`: real multilingual embeddings (default BAAI/bge-m3).
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Protocol

from app.config import Settings

TOKEN = re.compile(r"\w+", re.UNICODE)

# Small EN/FR stopword list so the lexical dev embedder ranks on content words.
_STOPWORDS_EN = (
    "a an and are as at be by can do does for from has have how i if in is it its my of on "
    "or our so that the their this to was we what when where which who will with without you "
    "your yours me am been being not no any all"
)
_STOPWORDS_FR = (
    "au aux avec ce ces dans de des du elle en est et il je la le les leur ma mais me mes mon "
    "ne nous on ou par pas pour qu que qui sa se ses son sur ta te tes ton tu un une vos votre "
    "vous y ete etre ai"
)
STOPWORDS = frozenset(f"{_STOPWORDS_EN} {_STOPWORDS_FR}".split())


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


class HashEmbedder:
    def __init__(self, dim: int) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in TOKEN.findall(_normalize(text)):
            if token in STOPWORDS:
                continue
            if len(token) > 3 and token.endswith("s"):
                token = token[:-1]  # crude plural folding: refunds -> refund
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[index] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, dim: int) -> None:
        from sentence_transformers import SentenceTransformer  # heavy, import lazily

        self._model = SentenceTransformer(model_name)
        self.dim = dim
        actual = self._model.get_sentence_embedding_dimension()
        if actual != dim:
            raise ValueError(f"EMBEDDING_DIM={dim} but {model_name} outputs {actual}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_dim)
    return HashEmbedder(settings.embedding_dim)
