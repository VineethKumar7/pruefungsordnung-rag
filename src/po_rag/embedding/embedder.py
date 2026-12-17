# Stage 3 of the RAG pipeline: turn text into dense vectors (embeddings).
# Sits between chunking (po_rag.chunking, gives Chunk objects) and the vector store
# (po_rag.vector_store, writes the vectors into pgvector). The ingestion CLI (po_rag.ingest)
# embeds passages here; the /ask endpoint (day 11) will embed the user's question here too.
#
# Two implementations share one small interface (the Embedder protocol):
#   - SentenceTransformerEmbedder: a real local multilingual model (default
#     intfloat/multilingual-e5-small, 384 dims). Runs on CPU or GPU, no API key, no cost.
#   - HashingEmbedder: a deterministic, dependency-free stand-in (hashed character n-grams).
#     Used in unit tests and CI so they never download a 470 MB model.

from __future__ import annotations  # Modern type hints.

import hashlib  # Stable hash for the hashing embedder (Python's hash() is salted per process).
import math  # Square root for L2 normalisation.
import re  # Word splitting in the hashing embedder.
import unicodedata  # NFC normalisation so "ü" is always one code point.
from collections.abc import Sequence  # Abstract input type: list or tuple of strings.
from dataclasses import dataclass  # Model profile record.
from typing import Any, Protocol  # Protocol = structural interface; Any for the model object.

from po_rag.chunking.models import Chunk  # Input data model from stage 2.

# Default model: multilingual E5 small. Why: trained on 100 languages incl. German, 384-dim
# vectors (small index, fast CPU inference), 512-token input. Larger options: -base (768),
# -large (1024) or BAAI/bge-m3 (1024, 8192 tokens) if the eval shows recall is too low.
DEFAULT_MODEL = "intfloat/multilingual-e5-small"

Vector = list[float]  # One embedding. Plain floats keep numpy out of the public interface.


@dataclass(frozen=True)
class ModelProfile:
    """How a specific embedding model expects its input.

    Why it exists: E5 models were trained with "query: " / "passage: " prefixes and lose
    several points of retrieval quality without them; bge-m3 uses no prefixes. Keeping this
    per model avoids sprinkling model-specific strings through the code.
    Fields: query_prefix and passage_prefix are prepended before encoding.
    """

    query_prefix: str = ""  # Prepended to user questions.
    passage_prefix: str = ""  # Prepended to document chunks.


def profile_for(model_name: str) -> ModelProfile:
    """Return the input conventions for a model name.

    Input: Hugging Face model id. Output: ModelProfile.
    Rule: any model with "e5" in its name gets the E5 prefixes; everything else none.
    What can go wrong: an unknown model that needs other prefixes silently gets none; add it here.
    """
    if "e5" in model_name.lower():  # intfloat/multilingual-e5-{small,base,large}[-instruct].
        return ModelProfile(query_prefix="query: ", passage_prefix="passage: ")
    return ModelProfile()  # bge-m3 and most sentence-transformers models: raw text.


def passage_text(chunk: Chunk) -> str:
    """Build the text that is embedded for one chunk: a short context header + the chunk.

    Why: a split § loses its title in the second half ("(3) Sie kann zweimal wiederholt
    werden." does not say *what*). Prepending "§ 12 Wiederholung von Prüfungen" puts the topic
    into every vector, which helps questions that use the title's words.
    Input: Chunk. Output: string (header line + text, or only text if there is no §/heading).
    Cannot fail. Note: the header is only embedded; the stored text stays the original chunk.
    """
    parts: list[str] = []  # Header pieces, joined with " - ".
    if chunk.heading:  # e.g. "Abschnitt II Prüfungen".
        parts.append(chunk.heading)
    if chunk.section_numbers:  # e.g. "§ 12 Wiederholung von Prüfungen".
        title = f" {chunk.section_title}" if chunk.section_title else ""
        parts.append(f"§ {chunk.section_numbers[0]}{title}")
    header = " - ".join(parts)  # Empty for a title page without heading.
    return f"{header}\n{chunk.text}" if header else chunk.text


class Embedder(Protocol):
    """Interface every embedder implements (structural typing: no base class needed).

    Why: ingestion and retrieval depend only on this, so tests can pass HashingEmbedder and
    production passes a real model, and swapping models is a config change.
    Attributes: model_name (stored next to each vector so mixed models are detected) and
    dim (vector length; fixes the pgvector column type vector(dim)).
    Contract: returned vectors are L2-normalised (length 1), one per input, same order.
    """

    model_name: str  # Identifier stored with every row.
    dim: int  # Vector dimension.

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        """Embed document chunks (adds the model's passage prefix)."""
        ...

    def embed_query(self, text: str) -> Vector:
        """Embed one user question (adds the model's query prefix)."""
        ...


class SentenceTransformerEmbedder:
    """Local embedding model via the sentence-transformers library (optional dependency).

    Why: runs fully offline after the first download, so regulation text never leaves the
    machine and there is no per-token cost. Install with `pip install -e ".[embed]"`.
    Inputs: model_name (HF id), device ("cpu", "cuda" or None = auto), batch_size.
    What can go wrong: ImportError if the extra is not installed (clear message below);
    first use downloads the model (~470 MB for e5-small) and needs internet once.
    """

    def __init__(
        self, model_name: str = DEFAULT_MODEL, device: str | None = None, batch_size: int = 32
    ) -> None:
        try:  # Lazy import: torch is heavy, and unit tests/CI never need it.
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # Give an actionable message instead of a bare traceback.
            raise ImportError(
                'sentence-transformers is not installed; run: pip install -e ".[embed]" '
                "(or use --embedder hashing for a model-free dry run)"
            ) from exc
        self.model_name = model_name  # Kept for the DB rows and logs.
        self.batch_size = batch_size  # Bigger = faster on GPU, more memory.
        self._profile = profile_for(model_name)  # Prefix conventions of this model.
        self._model: Any = SentenceTransformer(model_name, device=device)  # Loads weights.
        # e.g. 384 for e5-small. sentence-transformers >= 6 renamed the method; support both.
        get_dim = getattr(self._model, "get_embedding_dimension", None)  # New name (>= 6).
        if get_dim is None:  # Older releases only have the long name.
            get_dim = self._model.get_sentence_embedding_dimension
        dim = get_dim()
        if dim is None:  # Some custom models do not report it; we need it for the column type.
            raise ValueError(f"model {model_name} does not report its embedding dimension")
        self.dim: int = int(dim)

    def _encode(self, texts: list[str]) -> list[Vector]:
        """Run the model on already-prefixed texts and return normalised vectors as lists.

        normalize_embeddings=True makes every vector length 1, so cosine similarity equals the
        dot product and pgvector's cosine distance is well behaved. Inputs longer than the
        model limit (512 tokens for E5) are truncated by the library, not rejected.
        """
        if not texts:  # The model would return an oddly shaped array for an empty batch.
            return []
        arr = self._model.encode(
            texts,
            batch_size=self.batch_size,  # Texts per forward pass.
            normalize_embeddings=True,  # Unit length (see docstring).
            convert_to_numpy=True,  # One 2-D float32 array.
            show_progress_bar=False,  # Keep CLI output clean; the CLI prints its own summary.
        )
        return [[float(x) for x in row] for row in arr]  # numpy -> plain Python floats.

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        """Embed chunks with the passage prefix. Input: texts. Output: one vector per text."""
        return self._encode([self._profile.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> Vector:
        """Embed one question with the query prefix. Output: one vector."""
        return self._encode([self._profile.query_prefix + text])[0]


class HashingEmbedder:
    """Deterministic stand-in embedder: hashed word and character-trigram counts, normalised.

    Why it exists: tests and CI need vectors that behave somewhat like embeddings (texts that
    share words are closer) without downloading a model. It has no semantics: "Wiederholung"
    and "erneut ablegen" are unrelated here. Never use it for real answers.
    Inputs: dim (vector length, default 384 to match e5-small). Cannot fail on any text.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:  # A zero-length vector cannot be normalised or indexed.
            raise ValueError("dim must be > 0")
        self.dim = dim  # Column size in pgvector.
        self.model_name = f"hashing-{dim}"  # Distinct name so it never mixes with real vectors.

    def _features(self, text: str) -> list[str]:
        """Split text into lower-cased words plus character trigrams of each word.

        Trigrams make inflected German forms overlap ("Prüfung" / "Prüfungen").
        """
        words = re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())  # Unicode words.
        grams = [w[i : i + 3] for w in words for i in range(max(1, len(w) - 2))]  # Trigrams.
        return words + grams

    def _embed(self, text: str) -> Vector:
        """Hash every feature into one of `dim` buckets with a +/-1 sign, then normalise."""
        vec = [0.0] * self.dim  # Start with zeros.
        for feat in self._features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()  # Stable.
            bucket = int.from_bytes(digest[:4], "little") % self.dim  # Which dimension.
            sign = 1.0 if digest[4] & 1 else -1.0  # Random sign reduces collision bias.
            vec[bucket] += sign
        norm = math.sqrt(sum(x * x for x in vec))  # L2 length.
        if norm == 0.0:  # Empty text: return a fixed unit vector instead of NaNs.
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]  # Unit length, same contract as the real model.

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        """Embed each text independently. Output: one unit vector per input."""
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        """Embed a question exactly like a passage (no prefixes needed here)."""
        return self._embed(text)


def make_embedder(
    kind: str, model_name: str = DEFAULT_MODEL, device: str | None = None
) -> Embedder:
    """Build an embedder by CLI name: "model" (local real model) or "hashing" (test stand-in).

    Input: kind, model name, device. Output: an Embedder.
    What can go wrong: ValueError for an unknown kind; ImportError for "model" without the extra.
    """
    if kind == "model":
        return SentenceTransformerEmbedder(model_name, device=device)
    if kind == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown embedder kind: {kind!r} (use 'model' or 'hashing')")
