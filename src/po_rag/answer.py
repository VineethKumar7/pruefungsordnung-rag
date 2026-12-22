# Answer service: the "generation" half of RAG. Called by POST /ask in api/app.py.
# Flow: question -> retriever (embed + pgvector top-k, stage 3) -> numbered context ->
# prompt template (prompts/answer_de.txt) -> ChatModel (llm.py) -> reply with [n] markers ->
# markers replaced by "§ n, S. x" citations taken from chunk metadata.
# Why citations are rendered here and not by the model: the model only picks a source
# number; § and page numbers come from the parser, so the model cannot invent them.

from __future__ import annotations  # Modern type hints.

import re  # Finds [n] citation markers in the reply.
from collections.abc import Sequence  # Abstract input types.
from dataclasses import dataclass  # Result records.
from pathlib import Path  # Location of the prompt template.
from string import Template  # $placeholder substitution; safe with "{" "}" in legal text.
from typing import Protocol  # Retriever interface.

import psycopg  # PostgreSQL driver for the real retriever.

from po_rag.embedding import Embedder  # Turns the question into a query vector.
from po_rag.llm import ChatMessage, ChatModel  # LLM interface (real client or test fake).
from po_rag.vector_store import SearchHit, search  # Top-k cosine search over chunks.

# Default template ships inside the package, next to this module (included in the wheel).
DEFAULT_TEMPLATE_PATH = Path(__file__).parent / "prompts" / "answer_de.txt"

# Fixed reply when retrieval finds nothing: no LLM call, so no chance of a made-up answer.
NO_CONTEXT_ANSWER = "Dazu finde ich in den vorliegenden Prüfungsordnungen keine Angabe."

# "[1]", "[2][3]" and "[1, 2]" all match; group 1 holds the comma-separated numbers.
CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class Retriever(Protocol):
    """Anything that returns the k most relevant chunks for a question.

    Real implementations: PgVectorRetriever below and those in po_rag.retrieval.
    Tests pass a fake list of hits.
    """

    def retrieve(self, question: str, k: int) -> list[SearchHit]:
        """Return up to k hits, best first. May raise on DB errors."""
        ...


class PgVectorRetriever:
    """Embeds the question and runs the stage-3 HNSW search in Postgres.

    Inputs: database_url, an Embedder (same model as used at ingestion!), connect timeout and
    chunking strategy filter. Why a new connection per call: simple and correct for a
    low-traffic demo; a connection pool is the upgrade path (see README TODO).
    What can go wrong: DB down -> psycopg.OperationalError; a different embedding model than
    at ingestion -> dimension error or silently bad results.
    """

    def __init__(
        self,
        database_url: str,
        embedder: Embedder,
        timeout_s: int = 3,
        strategy: str | None = "section",
    ) -> None:
        self.database_url = database_url  # libpq connection string.
        self.embedder = embedder  # Shared, loaded once (model load takes seconds).
        self.timeout_s = timeout_s  # Connect timeout, same setting as /ready.
        self.strategy = strategy  # "section" chunks cite cleanly to one §.

    def retrieve(self, question: str, k: int) -> list[SearchHit]:
        """Embed the question as a query and return the top-k chunks. See class docstring."""
        vector = self.embedder.embed_query(question)  # Adds the "query: " prefix for e5.
        with psycopg.connect(self.database_url, connect_timeout=self.timeout_s) as conn:
            return search(conn, vector, k=k, strategy=self.strategy)


@dataclass(frozen=True)
class PromptTemplate:
    """The two message templates (system, user) read from the prompt file."""

    system: Template
    user: Template


@dataclass(frozen=True)
class Source:
    """One retrieved chunk as shown to the user: its number in the prompt, the hit, and
    whether the reply actually cited it."""

    number: int
    hit: SearchHit
    cited: bool


@dataclass(frozen=True)
class Answer:
    """Result of answer_question.

    answer: reply with [n] replaced by "[doc: § x, S. y]"; raw_answer: the model's text as is
    (useful for debugging and evaluation); sources: all retrieved chunks, numbered;
    model: the LLM name, or None if no LLM was called (empty retrieval).
    """

    answer: str
    raw_answer: str
    sources: list[Source]
    model: str | None


def load_template(path: Path = DEFAULT_TEMPLATE_PATH) -> PromptTemplate:
    """Parse a prompt file with "=== system ===" and "=== user ===" sections.

    Why a file: prompt wording changes often and is reviewed like text, not code; keeping it
    out of Python makes diffs readable and lets the eval (day 14) compare prompt versions.
    Lines starting with "#" are comments. Output: PromptTemplate.
    What can go wrong: missing section -> ValueError; missing file -> FileNotFoundError.
    """
    sections: dict[str, list[str]] = {}  # Section name -> its lines.
    current: str | None = None  # No section until the first marker.
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):  # Comment line, never sent to the model.
            continue
        marker = re.fullmatch(r"=== (\w+) ===", line.strip())  # Section header?
        if marker:
            current = marker.group(1)
            sections[current] = []
        elif current is not None:  # Text before the first marker is ignored.
            sections[current].append(line)
    if "system" not in sections or "user" not in sections:
        raise ValueError(f"{path}: needs '=== system ===' and '=== user ===' sections")
    return PromptTemplate(
        system=Template("\n".join(sections["system"]).strip()),
        user=Template("\n".join(sections["user"]).strip()),
    )


def build_context(hits: Sequence[SearchHit]) -> str:
    """Format hits as numbered sources: "[1] po_fb4: § 20, S. 14 (Titel)\\n<text>".

    Why the citation is in the header: it tells the model which § a passage belongs to, so
    it can choose the right source number. Input: hits, best first. Output: one string.
    """
    blocks = []
    for i, hit in enumerate(hits, start=1):  # 1-based: humans and models count from 1.
        title = f" ({hit.section_title})" if hit.section_title else ""  # Optional § title.
        blocks.append(f"[{i}] {hit.citation()}{title}\n{hit.text.strip()}")
    return "\n\n".join(blocks)  # Blank line between sources.


def build_messages(template: PromptTemplate, question: str, context: str) -> list[ChatMessage]:
    """Fill the template and return [system, user] messages.

    safe_substitute: a "$" inside the question or context (e.g. "$5") is left as is instead
    of raising KeyError. Output: the two messages for the LLM.
    """
    return [
        ChatMessage(role="system", content=template.system.safe_substitute()),
        ChatMessage(
            role="user",
            content=template.user.safe_substitute(context=context, question=question.strip()),
        ),
    ]


def render_citations(raw: str, hits: Sequence[SearchHit]) -> tuple[str, set[int]]:
    """Replace [n] markers with "[doc: § x, S. y]" and collect the valid numbers.

    Input: model reply, the hits that were numbered 1..len(hits). Output: (rendered text,
    set of cited source numbers). Numbers outside 1..len(hits) are hallucinated sources and
    are dropped from the text, so the user never sees a citation that points nowhere.
    """
    cited: set[int] = set()

    def replace(match: re.Match[str]) -> str:
        """Render one marker group like "[1, 3]" into one bracket per valid source."""
        numbers = [int(n) for n in match.group(1).split(",")]  # "1, 3" -> [1, 3].
        valid = [n for n in numbers if 1 <= n <= len(hits)]  # Drop invented numbers.
        cited.update(valid)
        return "".join(f"[{hits[n - 1].citation()}]" for n in valid)  # "" if none valid.

    rendered = CITATION_RE.sub(replace, raw)
    rendered = re.sub(r"[ \t]+([.,;:])", r"\1", rendered)  # Tidy " ." left by dropped markers.
    return rendered.strip(), cited


def answer_question(
    question: str,
    retriever: Retriever,
    llm: ChatModel,
    k: int = 5,
    template: PromptTemplate | None = None,
) -> Answer:
    """Answer a German question from the regulations, with § citations.

    Inputs: question, retriever, LLM, k (chunks in the prompt), optional template (default:
    prompts/answer_de.txt). Output: Answer. If retrieval returns nothing the LLM is not
    called and NO_CONTEXT_ANSWER is returned (cheaper and cannot hallucinate). If the model
    itself abstains, its citations are removed (seen in practice with qwen2.5:7b).
    What can go wrong: retriever errors (DB) and LLMError propagate to the caller (the API
    maps them to 503 / 502).
    """
    hits = retriever.retrieve(question, k)  # Best first.
    if not hits:  # Empty index or nothing matched: abstain without an LLM call.
        return Answer(answer=NO_CONTEXT_ANSWER, raw_answer="", sources=[], model=None)
    tpl = template or load_template()  # File read is cheap; callers may cache a template.
    messages = build_messages(tpl, question, build_context(hits))
    raw = llm.complete(messages)  # The only network call to the LLM.
    rendered, cited = render_citations(raw, hits)
    if NO_CONTEXT_ANSWER in raw:  # Model abstained but often still appends [n] markers:
        rendered, cited = NO_CONTEXT_ANSWER, set()  # citing sources for "nothing found" misleads.
    sources = [Source(number=i, hit=h, cited=i in cited) for i, h in enumerate(hits, start=1)]
    return Answer(answer=rendered, raw_answer=raw, sources=sources, model=llm.model_name)
