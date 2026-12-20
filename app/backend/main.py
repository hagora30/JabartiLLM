"""FastAPI application: JSON/SSE API plus the static single-page frontend."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .schemas import AskRequest
from .settings import APP_DIR, Settings, load_settings
from .text import detect_language

FRONTEND = APP_DIR / "frontend"


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None, backend=None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if backend is not None:
            app.state.backend = backend
        elif settings.mock:
            from .mock import MockBackend
            app.state.backend = MockBackend()
        else:
            from .inference import RealBackend
            app.state.backend = RealBackend(settings)
        yield

    app = FastAPI(title="Jabarti", version="1.0", lifespan=lifespan)
    app.state.settings = settings

    @app.get("/api/health")
    def health():
        return app.state.backend.health()

    @app.get("/api/examples")
    def examples():
        return json.loads(settings.examples_path.read_text(encoding="utf-8"))

    @app.get("/api/results")
    def results():
        if not settings.results_path.is_file():
            raise HTTPException(404, "docs/results.json not found")
        return JSONResponse(json.loads(settings.results_path.read_text(encoding="utf-8")))

    @app.post("/api/ask")
    def ask(req: AskRequest):
        be = app.state.backend

        def events():
            try:
                lang = detect_language(req.question)
                yield _sse({"type": "start", "mode": req.mode, "language": lang})
                chunks: list[dict] = []
                if req.mode in ("rag", "compare"):
                    chunks, ms = be.retrieve(req.question)
                    yield _sse({"type": "retrieval", "ms": round(ms), "chunks": chunks})
                branches = {"closedbook": ["closedbook"], "rag": ["rag"], "compare": ["closedbook", "rag"]}[req.mode]
                for branch in branches:
                    for event in be.run_branch(branch, req.question, lang, chunks,
                                               req.max_new_tokens, req.repeat_guard):
                        yield _sse(event)
                yield _sse({"type": "end"})
            except Exception as exc:                                   # surface errors to the UI
                yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    app.mount("/static", StaticFiles(directory=FRONTEND / "static"), name="static")

    @app.get("/")
    def index():
        return FileResponse(FRONTEND / "index.html")

    return app


app = create_app()
