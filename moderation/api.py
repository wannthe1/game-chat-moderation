"""HTTP API and moderator dashboard.

Run: python -m uvicorn moderation.api:app   then open http://127.0.0.1:8000
There is no login, so only accept connections from this computer.
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import ROOT
from .decode import decode
from .scorer import LABELS, Scorer
from .store import Store
from .text import clean

# Cutoffs were chosen on validation data. See "Decisions" in the README.
HERE = Path(__file__).parent
POLICY = json.loads((HERE / "policy.json").read_text())
SEVERITY = {"allow": 0, "review": 1, "block": 2}

Text = Annotated[str, StringConstraints(min_length=1, max_length=500)]


class Message(BaseModel):
    text: Text


class Batch(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=64)


class Decision(BaseModel):
    action: Literal["allow", "review", "block"]
    reasons: list[Literal["toxic", "scam"]] = Field(description="Labels that caused a review or block")
    scores: dict[str, float]
    read_as: str = Field(description="The message after cleaning and undoing disguised spelling")


def decide(scores: dict[str, float]) -> tuple[str, list[str]]:
    """The strictest label wins. Uncertain messages go to a person, not a block."""
    per_label = {}
    for label, s in scores.items():
        rule = POLICY[label]
        # A null "block" cutoff means this label is never blocked without a person.
        blocked = rule["block"] is not None and s >= rule["block"]
        per_label[label] = "block" if blocked else "review" if s >= rule["review"] else "allow"
    return max(per_label.values(), key=SEVERITY.get), [l for l, a in per_label.items() if a != "allow"]


def moderate(state, texts: list[str]) -> list[Decision]:
    out = []
    for text, row in zip(texts, state.scorer.score(texts)):
        read_as = decode(clean(text))
        # Nothing readable (only spaces or invisible characters) means nothing to judge.
        scores = dict(zip(LABELS, map(float, row))) if read_as else dict.fromkeys(LABELS, 0.0)
        action, reasons = decide(scores)
        out.append(Decision(action=action, reasons=reasons, read_as=read_as,
                            scores={k: round(v, 3) for k, v in scores.items()}))
    state.store.add([{"text": t, **d.model_dump()} for t, d in zip(texts, out)])
    return out


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.scorer = Scorer()
    app.state.scorer.score(["warm up"])
    app.state.store = Store(Path(os.environ.get("MODERATION_DB", ROOT / "data/moderation.db")))
    yield


app = FastAPI(title="Game chat moderation", version="1.0", lifespan=lifespan)
# Refuse other host names, so a website cannot reach this server through a DNS trick.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/moderate")
def moderate_one(message: Message, request: Request) -> Decision:
    return moderate(request.app.state, [message.text])[0]


@app.post("/moderate/batch")
def moderate_many(batch: Batch, request: Request) -> list[Decision]:
    return moderate(request.app.state, batch.texts)


class Verdict(BaseModel):
    verdict: Literal["allow", "toxic", "scam"] | None = Field(description="null undoes an earlier verdict")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(HERE / "static/index.html", headers={
        "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'", "Cache-Control": "no-cache"})


@app.get("/api/queue")
def queue(request: Request, view: Literal["review", "blocked", "done"] = "review") -> list[dict]:
    return request.app.state.store.queue(view)


@app.put("/api/messages/{message_id}/verdict", status_code=204)
def judge(message_id: int, body: Verdict, request: Request):
    if not request.app.state.store.judge(message_id, body.verdict):
        raise HTTPException(404, "Message not found, or its text has expired")


@app.get("/api/stats")
def stats(request: Request, days: Annotated[int, Query(ge=1, le=90)] = 7) -> dict:
    return request.app.state.store.stats(days)


@app.get("/api/export", response_class=PlainTextResponse)
def export(request: Request):
    """Moderator decisions as JSON lines, for retraining."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in request.app.state.store.reviewed())
