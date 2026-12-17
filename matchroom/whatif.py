"""What-if fan-out: split Monte Carlo rollouts into batches and run them in parallel.

Runners are async generators yielding (scenario_index, batch_result) as each
batch finishes, so the UI can redraw win-probability curves while work is
still in flight.

- LocalRunner: a process pool on this machine (no Modal needed).
- SandboxRunner: one Modal Sandbox per batch (the hero demo).
- MapRunner: a Modal Function fanned out with .map (fallback if Sandboxes are slow to start).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from typing import AsyncIterator

from . import sim


def plan_jobs(state: dict, scenarios: list[dict], rollouts: int, batch: int) -> list[dict]:
    snap = dict(state)
    snap["events"] = []
    jobs = []
    for si, sc in enumerate(scenarios):
        remaining, b = rollouts, 0
        while remaining > 0:
            n = min(batch, remaining)
            jobs.append({"scenario": si, "state": snap, "iv": sc["iv"], "n": n,
                         "seed": 1000 * si + b + state["minute"] * 7919})
            remaining -= n
            b += 1
    return jobs


def run_job(job: dict) -> dict:
    """Run one batch. The result carries its scenario index so fan-outs can regroup."""
    res = sim.rollout_batch(job["state"], job["iv"], job["n"], job["seed"])
    res["scenario"] = job["scenario"]
    return res


def encode_job(job: dict) -> str:
    return base64.b64encode(json.dumps(job).encode()).decode()


class LocalRunner:
    name = "local process pool"

    def __init__(self, workers: int | None = None):
        self.pool = ProcessPoolExecutor(max_workers=workers or os.cpu_count())

    async def run(self, jobs: list[dict]) -> AsyncIterator[tuple[int, dict]]:
        loop = asyncio.get_running_loop()
        futs = [loop.run_in_executor(self.pool, run_job, j) for j in jobs]
        for fut in asyncio.as_completed(futs):
            res = await fut
            yield res["scenario"], res


_SANDBOX_MAIN = """
import base64, json, sys
job = json.loads(base64.b64decode(sys.argv[1]))
res = rollout_batch(job["state"], job["iv"], job["n"], job["seed"])
res["scenario"] = job["scenario"]
print(json.dumps(res))
"""


class SandboxRunner:
    """Each batch runs in its own Modal Sandbox.

    The sandbox image is plain Python with no local files: we ship sim.py's source
    (stdlib only) as the script itself, so nothing has to be built or mounted per run.
    Any batch that fails or is slow falls back to `fallback(job)` (a Modal Function
    call), so the UI never hangs.
    """

    name = "Modal Sandboxes"

    def __init__(self, app, image, fallback=None, max_concurrency: int = 50,
                 timeout_s: float = 45):
        self.app, self.image, self.fallback = app, image, fallback
        self.sem = asyncio.Semaphore(max_concurrency)
        self.timeout_s = timeout_s
        self.broken = False  # after a failure, send the rest straight to the fallback
        self.script = (Path(sim.__file__).read_text() + _SANDBOX_MAIN)

    async def _sandbox(self, job: dict) -> dict:
        import modal

        sb = await modal.Sandbox.create.aio(
            "python", "-c", self.script, encode_job(job),
            app=self.app, image=self.image, timeout=180,
        )
        await sb.wait.aio()
        out = await sb.stdout.read.aio()
        if not out.strip():
            err = await sb.stderr.read.aio()
            raise RuntimeError(f"sandbox exited {sb.returncode} with no output: {err[-500:]}")
        return json.loads(out.strip().splitlines()[-1])

    async def _one(self, job: dict) -> tuple[int, dict]:
        async with self.sem:
            try:
                if self.broken:
                    raise RuntimeError("sandboxes unavailable this run")
                res = await asyncio.wait_for(self._sandbox(job), self.timeout_s)
                res["via"] = "sandbox"
            except Exception as e:
                if not self.broken:
                    print(f"sandbox batch failed ({e!r}); falling back for the rest")
                self.broken = True
                if self.fallback is None:
                    res = await asyncio.to_thread(run_job, job)
                    res["via"] = "local"
                else:
                    res = await self.fallback(job)
                    res["via"] = "function"
        return job["scenario"], res

    async def run(self, jobs):
        self.broken = False
        for fut in asyncio.as_completed([self._one(j) for j in jobs]):
            yield await fut


class MapRunner:
    """Fan out over a Modal Function with .map (one container per batch)."""

    name = "Modal Function .map"

    def __init__(self, fn):
        self.fn = fn

    async def run(self, jobs):
        async for res in self.fn.map.aio(jobs, order_outputs=False):
            yield res["scenario"], res


async def stream_whatif(runner, state: dict, scenarios: list[dict], rollouts: int = 400,
                        batch: int = 50) -> AsyncIterator[dict]:
    """Yield progress messages: one per finished batch, then a final summary."""
    # Keep the fan-out to a few dozen batches: plenty of parallelism, few cold starts.
    batch = max(batch, -(-rollouts * len(scenarios) // 40))
    jobs = plan_jobs(state, scenarios, rollouts, batch)
    per: dict[int, list[dict]] = {i: [] for i in range(len(scenarios))}
    total, done = len(jobs), 0
    yield {"type": "start", "runner": runner.name, "jobs": total,
           "minute": state["minute"], "labels": [s["label"] for s in scenarios]}
    async for si, res in runner.run(jobs):
        per[si].append(res)
        done += 1
        yield {"type": "progress", "done": done, "total": total, "scenario": si, "via": res.get("via"),
               "result": sim.merge_batches(per[si])}
    yield {"type": "done", "results": [sim.merge_batches(per[i]) for i in per]}
