"""FastAPI app shared by local mode and Modal mode.

Run locally:  python -m matchroom.server   (then open http://localhost:8000)
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from . import engine, sim, whatif

STATIC = Path(__file__).parent / "static"


class Backend:
    """What differs between local and Modal: where state lives, how the loop runs,
    and how what-if rollouts fan out."""

    def __init__(self, store, start_loop, runner, label: str):
        self.store, self.start_loop, self.runner, self.label = store, start_loop, runner, label


def local_backend() -> Backend:
    store = engine.LocalStore()

    def start_loop(run_id):
        threading.Thread(target=engine.run_loop, args=(store, run_id), daemon=True).start()

    return Backend(store, start_loop, whatif.LocalRunner(), "local")


class Control(BaseModel):
    action: str  # pause | resume | restart | speed
    value: float | None = None


class Intervene(BaseModel):
    iv: dict


class WhatIf(BaseModel):
    scenarios: list[dict] | None = None  # [{label, iv}]; defaults to suggestions
    rollouts: int = 400
    batch: int = 50


def _sse(obj) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def create_app(backend: Backend) -> FastAPI:
    app = FastAPI(title="What-If Match Room")
    store = backend.store

    def ensure_match():
        if store.get("state") is None:
            backend.start_loop(engine.reset(store))

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text()

    @app.get("/api/state")
    def state():
        ensure_match()
        s = store.get("state")
        return {"state": sim.public_view(s), "control": store.get("control"),
                "whatifs": sim.suggest_whatifs(s), "mode": backend.label}

    @app.get("/api/stream")
    async def stream():
        await asyncio.to_thread(ensure_match)

        async def gen():
            last = None
            while True:
                s = await asyncio.to_thread(store.get, "state")
                c = await asyncio.to_thread(store.get, "control")
                key = (s["minute"], len(s["events"]), json.dumps(c), s["home"]["subs_left"],
                       s["home"]["press"])
                if key != last:
                    last = key
                    yield _sse({"state": sim.public_view(s), "control": c,
                                "whatifs": sim.suggest_whatifs(s), "mode": backend.label})
                await asyncio.sleep(0.4)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    @app.post("/api/control")
    def control(body: Control):
        ensure_match()
        c = dict(store.get("control") or engine.DEFAULT_CONTROL)
        if body.action == "restart":
            backend.start_loop(engine.reset(store, int(body.value) if body.value else None))
            return {"ok": True}
        if body.action == "pause":
            c["paused"] = True
        elif body.action == "resume":
            c["paused"] = False
        elif body.action == "speed" and body.value:
            c["seconds_per_minute"] = max(0.2, float(body.value))
        store.put("control", c)
        return {"ok": True, "control": c}

    @app.post("/api/intervene")
    def intervene(body: Intervene):
        store.push_command({"action": "intervene", "iv": body.iv})
        return {"ok": True}

    @app.post("/api/whatif")
    async def run_whatif(body: WhatIf):
        def freeze():
            # Freeze the match while we think, like a manager calling a timeout.
            ensure_match()
            c = dict(store.get("control") or engine.DEFAULT_CONTROL)
            c["paused"] = True
            store.put("control", c)
            return store.get("state")

        s = await asyncio.to_thread(freeze)
        scenarios = body.scenarios or sim.suggest_whatifs(s)
        rollouts = max(10, min(body.rollouts, 5000))

        async def gen():
            async for msg in whatif.stream_whatif(backend.runner, s, scenarios, rollouts,
                                                  max(5, body.batch)):
                yield _sse(msg)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    return app


def main():
    import uvicorn

    uvicorn.run(create_app(local_backend()), host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
