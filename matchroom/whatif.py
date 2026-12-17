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


class SandboxRunner:
    """Each batch runs as `python -m matchroom.rollout_cli <job>` in its own Sandbox."""

    name = "Modal Sandboxes"

    def __init__(self, app, image, max_concurrency: int = 64):
        self.app, self.image = app, image
        self.sem = asyncio.Semaphore(max_concurrency)

    async def _one(self, job: dict) -> tuple[int, dict]:
        import modal

        async with self.sem:
            sb = await modal.Sandbox.create.aio(
                "python", "-m", "matchroom.rollout_cli", encode_job(job),
                app=self.app, image=self.image, timeout=180, cpu=1.0,
            )
            try:
                out = await sb.stdout.read.aio()
                await sb.wait.aio()
            finally:
                await sb.terminate.aio()
        res = json.loads(out.strip().splitlines()[-1])
        return res["scenario"], res

    async def run(self, jobs):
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
    jobs = plan_jobs(state, scenarios, rollouts, batch)
    per: dict[int, list[dict]] = {i: [] for i in range(len(scenarios))}
    total, done = len(jobs), 0
    yield {"type": "start", "runner": runner.name, "jobs": total,
           "minute": state["minute"], "labels": [s["label"] for s in scenarios]}
    async for si, res in runner.run(jobs):
        per[si].append(res)
        done += 1
        yield {"type": "progress", "done": done, "total": total, "scenario": si,
               "result": sim.merge_batches(per[si])}
    yield {"type": "done", "results": [sim.merge_batches(per[i]) for i in per]}
