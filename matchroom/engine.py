"""The live match loop, written against a tiny Store interface.

The "live feed" is a real match replayed from SkillCorner tracking. A loop
advances the match clock and publishes a snapshot to the store. Locally the
store is an in-memory dict + queue; on Modal it is a modal.Dict (snapshot,
controls) plus a modal.Queue (seek commands), and the loop runs in its own
Modal Function so the web endpoint stays stateless.
"""

from __future__ import annotations

import queue
import threading
import time

from . import commentary, replay

TICK_S = 0.5
DEFAULT_CONTROL = {"paused": False, "speed": 10.0}   # match seconds per real second


class LocalStore:
    def __init__(self):
        self.d: dict = {}
        self.q: queue.Queue = queue.Queue()
        self.eq: queue.Queue = queue.Queue()

    def push_event(self, ev: dict):
        self.eq.put(ev)

    def drain_events(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self.eq.get_nowait())
            except queue.Empty:
                return out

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
    """Per-player numbers and the snapshot live in a Dict; match events stream through
    a Queue (`events`), UI commands through another (`q`)."""

    def __init__(self, d, q, events):
        self.d, self.q, self.events = d, q, events

    def push_event(self, ev: dict):
        self.events.put(ev)

    def drain_events(self) -> list[dict]:
        return self.events.get_many(500, block=False)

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
    # Per-player numbers, keyed by player id, for anything that wants them without the snapshot.
    store.put("players", {p["id"]: {k: p[k] for k in ("name", "minutes", "distance_km", "sprints",
                                                      "fatigue", "risk", "pct_of_season", "flag")}
                          for side in ("home", "away") for p in snap[side]["players"] if p["used"]})
    return snap


def reset(store, start_minute: float = 0) -> str:
    """Start the replay from the top. Returns a run id; older loops see it and exit."""
    rp = replay.load()
    run_id = f"{rp.match_id}-{time.time():.3f}"
    store.drain_commands()
    store.drain_events()
    store.put("control", dict(DEFAULT_CONTROL))
    store.put("clock", rp.start_t + start_minute * 60)
    store.put("notes", [])
    store.put("run_id", run_id)
    publish(store, rp, rp.start_t + start_minute * 60, [])
    return run_id


def _add_note(store, rp: replay.Replay, t: float, notes: list[dict]):
    snap = rp.snapshot(t)
    n = commentary.note(snap)
    notes.append(n)
    store.put("notes", notes)
    store.push_event(n)
    if commentary.llm_available():
        # Upgrade the note with the model in the background so the replay never stalls.
        def upgrade():
            text = commentary.llm_text(commentary.prompt_for(snap, snap["events"]))
            if text:
                n.update(text=text, source="llm", model=commentary.LLM_LABEL)
                store.put("notes", notes)
                store.push_event(dict(n, update=True))

        threading.Thread(target=upgrade, daemon=True).start()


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
        # Analyst note every ANALYST_EVERY minutes and right after each goal.
        step = commentary.ANALYST_EVERY * 60
        goal = any(e["type"] == "goal" and prev < e["t"] <= t for e in rp.timeline)
        if t > prev and t > rp.start_t + 60 and (int(t // step) > int(prev // step) or goal):
            _add_note(store, rp, t, notes)
        for e in rp.timeline:
            if prev < e["t"] <= t:
                store.push_event(e)
        store.put("clock", t)
        publish(store, rp, t, notes)
        time.sleep(TICK_S)
