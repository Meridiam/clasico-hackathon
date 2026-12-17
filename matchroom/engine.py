"""The live match loop, written against a tiny Store interface.

Locally the store is an in-memory dict + queue. On Modal it is a modal.Dict
(match state, controls) plus a modal.Queue (commands from the UI), and the loop
runs in its own Modal Function so the web endpoint stays stateless.
"""

from __future__ import annotations

import queue
import random
import time

from . import commentary, sim

DEFAULT_CONTROL = {"paused": False, "seconds_per_minute": 2.0}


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


def reset(store, seed: int | None = None) -> str:
    """Start a fresh match. Returns a run id; older loops see it and exit."""
    seed = seed if seed is not None else random.randint(1, 10_000)
    state = sim.new_match(seed)
    sim._event(state, "kickoff", None,
               f"Kick-off: {state['home']['name']} v {state['away']['name']}.")
    run_id = f"{seed}-{time.time():.0f}"
    store.drain_commands()
    store.put("state", state)
    store.put("control", dict(DEFAULT_CONTROL))
    store.put("run_id", run_id)
    return run_id


def tick(store, rng: random.Random) -> dict:
    """Apply queued commands, then advance one minute unless paused."""
    state = store.get("state")
    control = store.get("control") or dict(DEFAULT_CONTROL)
    for cmd in store.drain_commands():
        if cmd.get("action") == "intervene":
            if not sim.apply_intervention(state, cmd["iv"], log=True):
                sim._event(state, "info", None, "That change isn't possible right now.")
    if not control.get("paused") and not state["finished"]:
        sim.step(state, rng, log=True)
        if state["minute"] % commentary.ANALYST_EVERY == 0:
            state["events"].append(commentary.analysis(state))
    store.put("state", state)
    return state


def run_loop(store, run_id: str, max_seconds: float = 3600):
    """Blocking loop. Exits when the match ends, is replaced, or times out."""
    rng = random.Random(run_id)
    t0 = time.time()
    while time.time() - t0 < max_seconds:
        if store.get("run_id") != run_id:
            return
        state = tick(store, rng)
        if state["finished"]:
            return
        spm = (store.get("control") or DEFAULT_CONTROL).get("seconds_per_minute", 2.0)
        time.sleep(max(0.2, float(spm)))
