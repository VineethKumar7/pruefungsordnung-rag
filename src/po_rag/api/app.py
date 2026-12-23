# FastAPI application factory: liveness (/health), readiness (/ready, checks Postgres +
# pgvector), POST /ask (retrieve top-k -> prompt -> German answer with § citations, see
# po_rag.answer), GET /documents/.../pages/... (page image behind a citation, see
# po_rag.documents) and, if it was built, the React UI from ui/dist at "/".
# Run with: `uvicorn --factory po_rag.api.app:create_app`.
# A factory (instead of a module-level `app`) means importing this module has no side effects
# and tests can build an app with fake settings and a fake DB check.

from __future__ import annotations  # Modern type hints.

import threading  # Lock for the lazy, one-time creation of the retriever.
from collections.abc import Callable  # Type of the injectable DB check.

import psycopg  # Only for its error base class (DB down -> 503).
from fastapi import FastAPI, HTTPException, Response, status  # Web framework + HTTP errors.
from fastapi.staticfiles import StaticFiles  # Serves the built React UI.
from pydantic import BaseModel, Field  # Request/response schemas (also shown in /docs).

from po_rag import __version__  # Reported by /health so we can see what is deployed.
from po_rag.answer import Retriever, answer_question, load_template
from po_rag.config import Settings, load_settings  # Env-based configuration.
from po_rag.db import DbStatus, check_database  # Readiness check against Postgres.
from po_rag.documents import DocumentStore, PageNotFound  # Titles and page images.
from po_rag.llm import ChatModel, LLMClient, LLMError  # LLM interface, OpenAI-SDK client.
from po_rag.retrieval import make_retriever  # Default retriever for the configured mode.

DbCheck = Callable[[Settings], DbStatus]  # settings -> status; tests pass a fake.


class HealthResponse(BaseModel):
    """Body of GET /health: the process is alive and which version it runs."""

    status: str
    version: str


class ReadyResponse(BaseModel):
    """Body of GET /ready: whether dependencies (Postgres + pgvector) are usable."""

    status: str  # "ready" or "not_ready".
    pgvector_version: str | None = None  # Installed extension version when ready.
    error: str | None = None  # Short reason when not ready (no secrets).


class AskRequest(BaseModel):
    """Body of POST /ask. Length limits keep prompts (and LLM cost) bounded."""

    question: str = Field(
        min_length=3, max_length=1000, examples=["Wie oft darf ich eine Prüfung wiederholen?"]
    )
    k: int | None = Field(
        default=None, ge=1, le=20, description="Chunks to retrieve (default: PO_RAG_TOP_K)"
    )


class SourceOut(BaseModel):
    """One retrieved chunk in the /ask response; `cited` = the answer refers to it."""

    number: int  # The [n] the model saw in its context.
    citation: str  # "doc_id: § x, S. y", same text as in the answer.
    doc_id: str
    doc_title: str | None  # Official German title; None if the document is not in sources.csv.
    pdf_url: str | None  # Official PDF on uni-koblenz.de, so a reader can check the original.
    section_numbers: list[str]
    page_numbers: list[int]
    section_title: str | None
    score: float  # Higher = better; scale depends on the retrieval mode (cosine, RRF, ...).
    cited: bool
    text: str  # Chunk text, so a reader can check the claim against the source.


class AnswerPartOut(BaseModel):
    """A piece of the answer: text, or a citation if `source` is set (= sources[].number)."""

    text: str
    source: int | None


class AskResponse(BaseModel):
    """Body of POST /ask: German answer with inline § citations, plus its sources."""

    answer: str  # Plain text; equals the joined text of all parts.
    parts: list[AnswerPartOut]  # Same answer, cut so a UI can make the citations clickable.
    sources: list[SourceOut]
    model: str | None  # LLM that wrote the answer; None when no source was found.


def _default_db_check(settings: Settings) -> DbStatus:
    """Production DB check: connect with the configured URL and timeout. See check_database."""
    return check_database(settings.database_url, settings.db_timeout_s)


def create_app(
    settings: Settings | None = None,
    db_check: DbCheck | None = None,
    retriever: Retriever | None = None,
    llm: ChatModel | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Why a factory: dependency injection without a framework; tests pass Settings, a fake
    db_check, a fake retriever and a fake LLM so they need no database, model or network.
    Inputs: optional settings (default: from env), db_check (default: real Postgres check),
    retriever (default: local embedder + pgvector, created on the first /ask because loading
    the model takes seconds and needs the optional [embed] extra) and llm (default: LLMClient
    from PO_RAG_LLM_* settings). Output: a configured FastAPI instance.
    Fails with ValueError at startup if the environment is invalid (see load_settings).
    """
    cfg = settings or load_settings()  # Read env once, at startup, not per request.
    check = db_check or _default_db_check
    chat = llm or LLMClient.from_settings(cfg)  # Cheap: the SDK does not connect yet.
    documents = DocumentStore(cfg.data_dir)  # Reads sources.csv once.
    template = load_template()  # Read the prompt file once; a broken file fails at startup.
    lazy: dict[str, Retriever] = {"r": retriever} if retriever else {}  # Filled on demand.
    lock = threading.Lock()  # Sync endpoints run in a thread pool: avoid two model loads.

    def get_retriever() -> Retriever:
        """Return the injected retriever or build the default one exactly once.
        Raises ImportError if sentence-transformers (the [embed] extra) is missing."""
        with lock:
            if "r" not in lazy:
                lazy["r"] = make_retriever(cfg)  # Loads the models the configured mode needs.
            return lazy["r"]

    app = FastAPI(
        title="pruefungsordnung-rag",
        version=__version__,
        description="German RAG assistant over public Uni Koblenz exam regulations.",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Liveness: answers as long as the process runs. Never touches the DB, so a DB
        outage does not make an orchestrator restart a healthy API process."""
        return HealthResponse(status="ok", version=__version__)

    @app.get(
        "/ready",
        response_model=ReadyResponse,
        responses={503: {"model": ReadyResponse}},  # Documents the failure shape in /docs.
    )
    def ready(response: Response) -> ReadyResponse:
        """Readiness: 200 if Postgres is reachable and pgvector is installed, else 503.
        Why 503: load balancers and compose healthchecks treat it as "do not route yet".
        Sync def on purpose: FastAPI runs it in a thread pool, so the blocking psycopg call
        does not block the event loop."""
        result = check(cfg)
        if not result.ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return ReadyResponse(status="not_ready", error=result.error)
        return ReadyResponse(status="ready", pgvector_version=result.pgvector_version)

    @app.post(
        "/ask",
        response_model=AskResponse,
        responses={502: {"description": "LLM failed"}, 503: {"description": "Search unavailable"}},
    )
    def ask(req: AskRequest) -> AskResponse:
        """Answer a German question with § citations (retrieve -> prompt -> LLM).
        Errors: 503 if the embedder or database is unavailable, 502 if the LLM call fails
        (upstream problem, not ours). Sync def: retrieval and the LLM call block, so FastAPI
        runs this in its thread pool. Error details are short and never contain secrets."""
        try:
            result = answer_question(
                req.question, get_retriever(), chat, k=req.k or cfg.top_k, template=template
            )
        except ImportError as exc:  # [embed] extra not installed (e.g. slim Docker image).
            raise HTTPException(
                503, "embedding model not installed (pip install .[embed])"
            ) from exc
        except psycopg.Error as exc:  # DB down, table missing, dimension mismatch.
            raise HTTPException(503, f"vector search failed: {type(exc).__name__}") from exc
        except LLMError as exc:  # Already a short, key-free message.
            raise HTTPException(502, str(exc)) from exc
        infos = {s.hit.doc_id: documents.get(s.hit.doc_id) for s in result.sources}  # Metadata.
        sources = [
            SourceOut(
                number=s.number,
                citation=s.hit.citation(),
                doc_id=s.hit.doc_id,
                doc_title=info.title if (info := infos[s.hit.doc_id]) else None,
                pdf_url=info.url if info else None,
                section_numbers=list(s.hit.section_numbers),
                page_numbers=list(s.hit.page_numbers),
                section_title=s.hit.section_title,
                score=round(s.hit.score, 4),  # 4 decimals are plenty for a reader.
                cited=s.cited,
                text=s.hit.text,
            )
            for s in result.sources
        ]
        parts = [AnswerPartOut(text=p.text, source=p.source) for p in result.parts]
        return AskResponse(answer=result.answer, parts=parts, sources=sources, model=result.model)

    @app.get(
        "/documents/{doc_id}/pages/{page_number}",
        response_class=Response,  # Raw bytes, not JSON.
        responses={
            200: {"content": {"image/png": {}}, "description": "The page as an image"},
            404: {"description": "Unknown document or page, or PDF not downloaded"},
        },
    )
    def page_image(doc_id: str, page_number: int) -> Response:
        """PNG of one PDF page (1-based), shown when a reader clicks a citation.
        404 if the document or page does not exist or the PDF was never downloaded.
        Sync def: rendering is CPU work and must not block the event loop."""
        try:
            png = documents.render_page(doc_id, page_number)
        except PageNotFound as exc:  # Message is safe to show, it contains no paths.
            raise HTTPException(404, str(exc)) from exc
        # Regulations rarely change: let the browser reuse a page for an hour when a reader
        # jumps back and forth between citations.
        return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    # Serving the UI from the API means one process, one origin and therefore no CORS setup.
    # Mounted last: routes match in order, so "/" must not hide the endpoints above.
    # Without a build (CI, backend development) the API simply runs without a UI.
    if cfg.ui_dir.is_dir():
        app.mount("/", StaticFiles(directory=cfg.ui_dir, html=True), name="ui")

    return app
