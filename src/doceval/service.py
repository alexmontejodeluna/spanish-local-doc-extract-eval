"""Local-only HTTP demo. All mutations operate on the fixed synthetic archive."""
from contextlib import asynccontextmanager
from os import environ
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .ledger import Conflict, Ledger
from .review import ROOT, report


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Review(Input):
    version: int = Field(ge=1)
    approve: bool


class Delivery(Input):
    fault: Literal["offline", "lost_ack", "none"] = "none"


def local_write(x_lab_action: str = Header()):
    # A browser must preflight cross-origin custom headers. No CORS is enabled.
    if x_lab_action != "simulate":
        raise HTTPException(403, "Use the simulator header")


def create_app(directory):
    @asynccontextmanager
    async def lifespan(app):
        app.state.store = Ledger(directory)
        app.state.store.import_archive()
        yield

    app = FastAPI(title="Invoice Review Lab", lifespan=lifespan, redoc_url=None)
    write = [Depends(local_write)]

    @app.exception_handler(Conflict)
    async def handle_conflict(_, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/")
    def home():
        page = (ROOT / "review_lab" / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(page.replace('data-server="off"', 'data-server="on"', 1))

    @app.get("/api/report")
    def evaluate():
        return report()

    @app.get("/api/queue")
    def queue():
        return app.state.store.snapshot()

    @app.post("/api/review/{key}", dependencies=write)
    def decide(key: str, data: Review):
        app.state.store.review(key, data.version, data.approve)
        return queue()

    @app.post("/api/dispatch", dependencies=write)
    def dispatch(data: Delivery):
        app.state.store.dispatch(data.fault)
        return queue()

    @app.post("/api/reconcile/{key}", dependencies=write)
    def reconcile(key: str):
        app.state.store.reconcile(key)
        return queue()

    return app


app = create_app(Path(environ.get("LAB_DATA", ".invoice-lab")))
