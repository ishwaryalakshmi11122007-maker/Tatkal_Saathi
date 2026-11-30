
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.parser import parse_request
from backend.session_engine import Engine
from backend.providers.mock import MockProvider
from backend.providers.railcore import RailCoreProvider

BASE = Path(__file__).resolve().parent.parent


def load_env():
    env_file = BASE / ".env"
    if not env_file.exists():
        return

    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(
            key.strip(), value.strip().strip('"').strip("'")
        )


load_env()

if os.getenv("RAILCORE_KEY"):
    provider = RailCoreProvider()
    print("Tatkal Saathi: RailCore live search enabled")
else:
    provider = MockProvider()
    print("Tatkal Saathi: Mock train data enabled")

engine = Engine(provider)

app = FastAPI(title="Tatkal Saathi")


class ParseIn(BaseModel):
    text: str


class ChatIn(BaseModel):
    session_id: str
    text: str


class PayIn(BaseModel):
    session_id: str


def _require(session_id: str):
    if session_id not in engine.sessions:
        raise HTTPException(status_code=404, detail="Unknown session")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/parse")
def api_parse(body: ParseIn):
    return parse_request(body.text)


@app.post("/api/session")
def new_session():
    sess, reply = engine.start()
    return {"session_id": sess.id, **reply.model_dump()}


@app.post("/api/chat")
def chat(body: ChatIn):
    _require(body.session_id)
    return engine.chat(body.session_id, body.text).model_dump()


@app.post("/api/pay")
def pay(body: PayIn):
    _require(body.session_id)
    return engine.pay(body.session_id).model_dump()


app.mount("/static", StaticFiles(directory=BASE / "frontend"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE / "frontend" / "index.html")
