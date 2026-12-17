# Unit tests for stage 3 (embeddings) and the DB-free helpers of the vector store and the
# ingestion job. No model download and no database: they use HashingEmbedder and pure functions.

from __future__ import annotations  # Modern type hints.

import math  # Vector length checks.

import pytest  # Test framework.

from po_rag.chunking import Chunk  # Input model.
from po_rag.embedding import HashingEmbedder, make_embedder, passage_text, profile_for
from po_rag.ingest import chunk_size, plan_embedding  # Pure ingestion helpers.
from po_rag.vector_store import content_hash, to_vector_literal  # Pure store helpers.


def _chunk(
    idx: int, text: str, sections: tuple[str, ...] = ("12",), title: str | None = "Wiederholung"
) -> Chunk:
    """Build a small section chunk for tests."""
    return Chunk(
        chunk_id=f"doc:section:{idx}",
        doc_id="doc",
        strategy="section",
        index=idx,
        text=text,
        n_tokens=len(text.split()),
        page_numbers=(3,),
        section_numbers=sections,
        section_title=title,
        heading="Abschnitt II",
    )


def _cos(a: list[float], b: list[float]) -> float:
    """Dot product = cosine similarity for unit vectors."""
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_e5_models_get_prefixes_and_others_do_not() -> None:
    """E5 needs "query: "/"passage: "; bge-m3 takes raw text."""
    e5 = profile_for("intfloat/multilingual-e5-small")
    assert (e5.query_prefix, e5.passage_prefix) == ("query: ", "passage: ")
    bge = profile_for("BAAI/bge-m3")
    assert (bge.query_prefix, bge.passage_prefix) == ("", "")


def test_passage_text_prepends_heading_and_section_title() -> None:
    """The context header carries the topic of a split § into every chunk."""
    text = passage_text(_chunk(0, "(3) Sie kann zweimal wiederholt werden."))
    assert text.splitlines()[0] == "Abschnitt II - § 12 Wiederholung"
    assert text.endswith("(3) Sie kann zweimal wiederholt werden.")


def test_passage_text_without_metadata_is_plain_text() -> None:
    """A title page chunk (no §, no heading) is embedded as is."""
    c = Chunk("d:fixed:0", "d", "fixed", 0, "Prüfungsordnung", 1, (1,), (), None, None)
    assert passage_text(c) == "Prüfungsordnung"


def test_hashing_embedder_is_unit_length_and_deterministic() -> None:
    """Same contract as the real model: one unit vector per text, stable across calls."""
    emb = HashingEmbedder(dim=64)
    a, b = emb.embed_passages(["Die Prüfung", "Die Prüfung"])
    assert len(a) == 64
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-9)
    assert a == b
    assert emb.embed_query("") != [0.0] * 64  # Empty text still gives a valid unit vector.


def test_hashing_embedder_ranks_word_overlap_higher() -> None:
    """Texts that share (inflected) words are closer than unrelated ones."""
    emb = HashingEmbedder()
    q = emb.embed_query("Wie oft darf ich eine Prüfung wiederholen?")
    near, far = emb.embed_passages(
        ["Eine nicht bestandene Prüfung darf zweimal wiederholt werden.", "Die Regelstudienzeit"]
    )
    assert _cos(q, near) > _cos(q, far)


def test_make_embedder_rejects_unknown_kind() -> None:
    """Typos in --embedder fail early with a clear message."""
    with pytest.raises(ValueError, match="unknown embedder"):
        make_embedder("openai")


def test_vector_literal_format() -> None:
    """pgvector text input: brackets, comma-separated, no spaces."""
    assert to_vector_literal([0.5, -1.0, 0.25]) == "[0.5,-1,0.25]"


def test_content_hash_changes_with_model_and_text() -> None:
    """Switching model or editing text must force a re-embedding."""
    base = content_hash("m1", "text")
    assert base == content_hash("m1", "text")
    assert base != content_hash("m2", "text")
    assert base != content_hash("m1", "text!")


def test_plan_embedding_skips_unchanged_chunks() -> None:
    """Only new or changed chunks are sent to the (slow) model."""
    chunks = [_chunk(0, "alpha"), _chunk(1, "beta"), _chunk(2, "gamma")]
    texts, hashes, todo = plan_embedding(chunks, "m", existing={})
    assert todo == [0, 1, 2]  # Empty table: embed everything.
    existing = {chunks[0].chunk_id: hashes[0], chunks[1].chunk_id: "stale"}
    _, _, todo2 = plan_embedding(chunks, "m", existing)
    assert todo2 == [1, 2]  # 0 unchanged, 1 changed, 2 new.
    assert texts[0].startswith("Abschnitt II - § 12")  # Embedded text includes the header.


def test_chunk_size_defaults_per_strategy() -> None:
    """--size wins; otherwise fixed and section keep their own defaults."""
    assert chunk_size("fixed", None) == 200
    assert chunk_size("section", None) == 300
    assert chunk_size("section", 50) == 50
