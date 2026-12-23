# Tests for the answer service (src/po_rag/answer.py): prompt template parsing, numbered
# context, citation rendering and the abstain path. Retriever and LLM are fakes, so no
# database, embedding model or network is needed.

from __future__ import annotations  # Modern type hints.

from pathlib import Path

import pytest

from po_rag.answer import (
    NO_CONTEXT_ANSWER,
    AnswerPart,
    answer_question,
    build_context,
    build_messages,
    load_template,
    split_citations,
)
from po_rag.llm import ChatMessage
from po_rag.vector_store import SearchHit

HITS = [
    SearchHit(
        "c1",
        "po_fb4",
        "Eine Prüfung kann zweimal wiederholt werden.",
        (14,),
        ("20",),
        "Wiederholung",
        0.88,
    ),
    SearchHit("c2", "po_mba", "Die Bachelorarbeit umfasst 12 LP.", (9, 10), ("15",), None, 0.80),
]


class FakeRetriever:
    """Returns fixed hits and records the k it was asked for."""

    def __init__(self, hits: list[SearchHit]) -> None:
        """Store the hits to return; calls starts empty."""
        self.hits = hits
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, question: str, k: int) -> list[SearchHit]:
        """Record (question, k) and return the first k stored hits."""
        self.calls.append((question, k))
        return self.hits[:k]


class FakeLLM:
    """Returns a fixed reply and records the messages it received."""

    model_name = "fake-llm"

    def __init__(self, reply: str) -> None:
        """Store the canned reply; seen starts empty."""
        self.reply = reply
        self.seen: list[list[ChatMessage]] = []

    def complete(self, messages: list[ChatMessage]) -> str:
        """Record the messages and return the canned reply."""
        self.seen.append(messages)
        return self.reply


def test_default_template_has_both_sections_and_placeholders() -> None:
    """The shipped prompt file parses, drops comments and asks for German + [n] citations."""
    tpl = load_template()
    assert "Deutsch" in tpl.system.template and "#" not in tpl.system.template[:1]
    assert "$context" in tpl.user.template and "$question" in tpl.user.template


def test_template_without_user_section_fails(tmp_path: Path) -> None:
    """A broken prompt file is rejected with a clear error."""
    bad = tmp_path / "p.txt"
    bad.write_text("=== system ===\nHallo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="user"):
        load_template(bad)


def test_context_is_numbered_with_citations() -> None:
    """Each source gets [n], its § / page citation and the title when present."""
    ctx = build_context(HITS)
    assert ctx.startswith("[1] po_fb4: § 20, S. 14 (Wiederholung)\nEine Prüfung")
    assert "[2] po_mba: § 15, S. 9-10\nDie Bachelorarbeit" in ctx


def test_messages_fill_question_and_keep_dollar_signs() -> None:
    """safe_substitute fills placeholders and leaves a stray "$" in user text alone."""
    msgs = build_messages(load_template(), " Kostet das $5? ", "KONTEXT")
    assert [m.role for m in msgs] == ["system", "user"]
    assert "KONTEXT" in msgs[1].content and "Frage: Kostet das $5?" in msgs[1].content


def test_split_citations_maps_numbers_and_drops_invented_ones() -> None:
    """[1] and [1, 2] become citation parts in reading order; [7] (no such source) disappears."""
    parts = split_citations("Zweimal [1]. Siehe auch [1, 2]. Erfunden [7].", HITS)
    assert parts == [
        AnswerPart("Zweimal "),
        AnswerPart("[po_fb4: § 20, S. 14]", source=1),
        AnswerPart(". Siehe auch "),
        AnswerPart("[po_fb4: § 20, S. 14]", source=1),
        AnswerPart("[po_mba: § 15, S. 9-10]", source=2),
        AnswerPart(". Erfunden."),
    ]


def test_answer_question_end_to_end_with_fakes() -> None:
    """Retrieve -> prompt -> LLM -> rendered citations; sources flag what was cited."""
    retriever, llm = FakeRetriever(HITS), FakeLLM("Sie dürfen zweimal wiederholen [1].")
    result = answer_question("Wie oft darf ich wiederholen?", retriever, llm, k=2)
    assert retriever.calls == [("Wie oft darf ich wiederholen?", 2)]
    assert result.answer == "Sie dürfen zweimal wiederholen [po_fb4: § 20, S. 14]."
    assert [s.cited for s in result.sources] == [True, False]
    assert result.model == "fake-llm"
    assert "Eine Prüfung kann zweimal" in llm.seen[0][1].content  # Context reached the LLM.


def test_no_hits_abstains_without_calling_llm() -> None:
    """Empty retrieval returns the fixed German answer and never calls the LLM."""
    llm = FakeLLM("should not be used")
    result = answer_question("Irgendwas?", FakeRetriever([]), llm)
    assert result.answer == NO_CONTEXT_ANSWER and result.model is None
    assert llm.seen == []


def test_model_abstention_drops_citations() -> None:
    """If the model says "keine Angabe" but still cites, the citations are removed."""
    llm = FakeLLM(f"{NO_CONTEXT_ANSWER} [1][2]")
    result = answer_question("Mensa vegan?", FakeRetriever(HITS), llm)
    assert result.answer == NO_CONTEXT_ANSWER
    assert not any(s.cited for s in result.sources)
