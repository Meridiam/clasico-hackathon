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

from . import engine, replay, whatif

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
    action: str  # pause | resume | restart | speed | seek
    value: float | None = None


class WhatIf(BaseModel):
    side: str = "home"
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

    def clock() -> float:
        return store.get("clock") or replay.load().start_t

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text()

    @app.get("/api/state")
    def state():
        ensure_match()
        return {"state": store.get("state"), "control": store.get("control"), "mode": backend.label}

    @app.get("/api/stream")
    async def stream():
        await asyncio.to_thread(ensure_match)

        async def gen():
            last = None
            while True:
                s, c, new = await asyncio.to_thread(
                    lambda: (store.get("state"), store.get("control"), store.drain_events()))
                key = (s["t"], json.dumps(s["events"][-10:]), json.dumps(c))
                if key != last or new:
                    last = key
                    # new_events: what came off the match-event Queue since the last push.
                    yield _sse({"state": s, "control": c, "mode": backend.label, "new_events": new})
                await asyncio.sleep(0.25)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    @app.post("/api/control")
    def control(body: Control):
        ensure_match()
        c = dict(store.get("control") or engine.DEFAULT_CONTROL)
        if body.action == "restart":
            backend.start_loop(engine.reset(store))
            return {"ok": True}
        if body.action == "seek" and body.value is not None:
            store.push_command({"action": "seek", "minute": float(body.value)})
            return {"ok": True}
        if body.action == "pause":
            c["paused"] = True
        elif body.action == "resume":
            c["paused"] = False
        elif body.action == "speed" and body.value:
            c["speed"] = max(1.0, float(body.value))
        store.put("control", c)
        return {"ok": True, "control": c}

    @app.get("/api/moments")
    def moments():
        return replay.load().key_moments()

    @app.get("/api/whatifs")
    def whatifs(side: str = "home"):
        ensure_match()
        return replay.load().suggest_whatifs(clock(), side)

    @app.post("/api/whatif")
    async def run_whatif(body: WhatIf):
        def freeze():
            # Freeze the match while we think, like a manager calling a timeout.
            ensure_match()
            c = dict(store.get("control") or engine.DEFAULT_CONTROL)
            c["paused"] = True
            store.put("control", c)
            return clock()

        t = await asyncio.to_thread(freeze)
        rp = replay.load()
        sim_state = rp.to_sim_state(t)
        scenarios = body.scenarios or rp.suggest_whatifs(t, body.side)
        rollouts = max(10, min(body.rollouts, 5000))

        async def gen():
            async for msg in whatif.stream_whatif(backend.runner, sim_state, scenarios, rollouts,
                                                  max(5, body.batch)):
                if msg["type"] == "start":
                    msg["side"] = body.side
                    msg["scenarios"] = scenarios
                if msg["type"] == "done":
                    # The replay knows the future: show what really happened next.
                    msg["actual"] = rp.actual_curve(t)
                yield _sse(msg)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    return app


def main():
    import uvicorn

    uvicorn.run(create_app(local_backend()), host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
