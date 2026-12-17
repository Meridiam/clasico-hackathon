"""Modal deployment of the What-If Match Room.

    modal serve modal_app.py     # dev, hot reload
    modal deploy modal_app.py    # stable URL

Pieces:
- run_match: a long-running Function that steps the sim and writes state to a Modal Dict.
- web: FastAPI (dashboard + SSE streams), stateless, reads the Dict.
- what-if: each rollout batch runs in its own Modal Sandbox (set MATCHROOM_FANOUT=map
  to use rollout_fn.map instead).
"""

import os

import modal

from matchroom import engine, server, whatif

APP_NAME = "matchroom"
app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]==0.115.*")
    .add_local_python_source("matchroom")
)

state_dict = modal.Dict.from_name("matchroom-state", create_if_missing=True)
cmd_queue = modal.Queue.from_name("matchroom-commands", create_if_missing=True)

FANOUT = os.environ.get("MATCHROOM_FANOUT", "sandbox")


@app.function(image=image, timeout=3600)
def run_match(run_id: str):
    engine.run_loop(engine.ModalStore(state_dict, cmd_queue), run_id)


@app.function(image=image, cpu=1.0, timeout=300)
def rollout_fn(job: dict) -> dict:
    return whatif.run_job(job)


@app.function(image=image, max_containers=1, timeout=3600,
              env={"MATCHROOM_FANOUT": FANOUT})
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    store = engine.ModalStore(state_dict, cmd_queue)
    if os.environ.get("MATCHROOM_FANOUT") == "map":
        runner = whatif.MapRunner(rollout_fn)
    else:
        sandbox_app = modal.App.lookup(APP_NAME, create_if_missing=True)
        runner = whatif.SandboxRunner(sandbox_app, image)
    backend = server.Backend(store, lambda run_id: run_match.spawn(run_id), runner, "modal")
    return server.create_app(backend)
