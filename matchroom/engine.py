"""The live match loop, written against a tiny Store interface.

The "live feed" is a real match replayed from SkillCorner tracking. A loop
advances the match clock and publishes a snapshot to the store. Locally the
store is an in-memory dict + queue; on Modal it is a modal.Dict (snapshot,
controls) plus a modal.Queue (seek commands), and the loop runs in its own
Modal Function so the web endpoint stays stateless.
"""

from __future__ import annotations

import queue
import time

from . import commentary, replay

TICK_S = 0.5
DEFAULT_CONTROL = {"paused": False, "speed": 10.0}   # match seconds per real second


class LocalStore:
    def __init__(self):
        self.d: dict = {}
        self.q: queue.Queue = queue.Queue()

    def get(self, key, default=None):
        return self.d.get(key, default)

    def put(self, key, value):
        self.d[key] = value

    def push_command(self, cmd: dict):
        self.q.put(cmd)

    def drain_commands(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out


class ModalStore:
    def __init__(self, d, q):
        self.d, self.q = d, q

    def get(self, key, default=None):
        return self.d.get(key, default)

    def put(self, key, value):
        self.d[key] = value

    def push_command(self, cmd: dict):
        self.q.put(cmd)

    def drain_commands(self) -> list[dict]:
        return self.q.get_many(100, block=False)


def publish(store, rp: replay.Replay, t: float, notes: list[dict]):
    snap = rp.snapshot(t)
    if notes:
        snap["events"] = sorted(snap["events"] + [n for n in notes if n["t"] <= t],
                                key=lambda e: e["t"])[-40:]
    store.put("state", snap)
    return snap


def reset(store, start_minute: float = 0) -> str:
    """Start the replay from the top. Returns a run id; older loops see it and exit."""
    rp = replay.load()
    run_id = f"{rp.match_id}-{time.time():.3f}"
    store.drain_commands()
    store.put("control", dict(DEFAULT_CONTROL))
    store.put("clock", rp.start_t + start_minute * 60)
    store.put("notes", [])
    store.put("run_id", run_id)
    publish(store, rp, rp.start_t + start_minute * 60, [])
    return run_id


def run_loop(store, run_id: str, max_seconds: float = 3 * 3600):
    """Blocking loop. Exits when replaced or timed out; idles at full time."""
    rp = replay.load()
    t = store.get("clock") or rp.start_t
    notes = store.get("notes") or []
    t0 = time.time()
    while time.time() - t0 < max_seconds:
        if store.get("run_id") != run_id:
            return
        control = store.get("control") or DEFAULT_CONTROL
        for cmd in store.drain_commands():
            if cmd.get("action") == "seek":
                t = rp.start_t + float(cmd["minute"]) * 60
                notes = [n for n in notes if n["t"] <= t]
        prev = t
        if not control.get("paused") and t < rp.end_t:
            t = min(rp.end_t, t + TICK_S * float(control.get("speed", 10)))
        # Analyst note each time the clock crosses a multiple of ANALYST_EVERY minutes.
        step = commentary.ANALYST_EVERY * 60
        if int(t // step) > int(prev // step) and t > rp.start_t + 60:
            notes.append(commentary.analysis(rp.snapshot(int(t // step) * step)))
            store.put("notes", notes)
        store.put("clock", t)
        publish(store, rp, t, notes)
        time.sleep(TICK_S)
