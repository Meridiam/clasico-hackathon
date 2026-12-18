"""Modal deployment of the What-If Match Room.

    modal serve modal_app.py     # dev, hot reload
    modal deploy modal_app.py    # stable URL

Pieces:
- run_match: a long-running Function that replays a real match (SkillCorner tracking)
  and writes a live snapshot to a Modal Dict every half second.
- Commentator: a small instruct LLM served with vLLM on a Modal GPU. run_match asks it for
  live tactical commentary every 5 match minutes and after each goal.
- web: FastAPI (dashboard + SSE streams), stateless, reads the Dict.
- what-if: each rollout batch runs in its own Modal Sandbox (set MATCHROOM_FANOUT=map
  to use rollout_fn.map instead).

matchroom imports are inside functions so the GPU container doesn't need FastAPI.
"""

import os

import modal

APP_NAME = "matchroom"
app = modal.App(APP_NAME)

LLM_MODEL = os.environ.get("MATCHROOM_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
LLM_GPU = os.environ.get("MATCHROOM_LLM_GPU", "L4")
USE_GPU_LLM = os.environ.get("MATCHROOM_GPU_LLM", "1") != "0"
FANOUT = os.environ.get("MATCHROOM_FANOUT", "sandbox")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]==0.115.*")
    # The whole package dir, so the dashboard HTML and replay data ship too.
    .add_local_dir("matchroom", "/root/matchroom", ignore=["**/__pycache__/**"])
)

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    # transformers 5 dropped an attribute vLLM 0.11 needs, so pin below it.
    .uv_pip_install("vllm==0.11.0", "transformers>=4.56,<5", "huggingface_hub")
)
hf_cache = modal.Volume.from_name("matchroom-hf-cache", create_if_missing=True)

# Sandboxes run sim.py's source directly, so they need nothing but Python.
sandbox_image = modal.Image.debian_slim(python_version="3.12")

state_dict = modal.Dict.from_name("matchroom-state", create_if_missing=True)
cmd_queue = modal.Queue.from_name("matchroom-commands", create_if_missing=True)
event_queue = modal.Queue.from_name("matchroom-events", create_if_missing=True)


LLM_ENV = {"MATCHROOM_LLM_MODEL": LLM_MODEL, "MATCHROOM_LLM_GPU": LLM_GPU,
           "MATCHROOM_GPU_LLM": "1" if USE_GPU_LLM else "0"}


@app.cls(image=vllm_image, gpu=LLM_GPU, volumes={"/root/.cache/huggingface": hf_cache},
         scaledown_window=15 * 60, timeout=10 * 60, env=LLM_ENV)
class Commentator:
    @modal.enter()
    def load(self):
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=LLM_MODEL, max_model_len=4096, gpu_memory_utilization=0.85,
                       enforce_eager=True)
        self.params = SamplingParams(temperature=0.6, max_tokens=180)

    @modal.method()
    def generate(self, messages: list[dict]) -> str:
        out = self.llm.chat(messages, self.params, use_tqdm=False)
        return out[0].outputs[0].text.strip()


@app.function(image=image, timeout=3 * 3600, env=LLM_ENV)
def run_match(run_id: str):
    from matchroom import commentary, engine

    if USE_GPU_LLM:
        commentator = Commentator()
        commentator.generate.spawn([{"role": "user", "content": "Say ready."}])  # warm the GPU
        commentary.set_llm(lambda msgs: commentator.generate.remote(msgs),
                           f"{LLM_MODEL.split('/')[-1]} on Modal {LLM_GPU}")
    engine.run_loop(engine.ModalStore(state_dict, cmd_queue, event_queue), run_id)


@app.function(image=image, cpu=1.0, timeout=300)
def rollout_fn(job: dict) -> dict:
    from matchroom import whatif

    return whatif.run_job(job)


@app.function(image=image, max_containers=1, timeout=3600,
              env={"MATCHROOM_FANOUT": FANOUT})
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    from matchroom import engine, server, whatif

    store = engine.ModalStore(state_dict, cmd_queue, event_queue)
    if os.environ.get("MATCHROOM_FANOUT") == "map":
        runner = whatif.MapRunner(rollout_fn)
    else:
        sandbox_app = modal.App.lookup(f"{APP_NAME}-sandboxes", create_if_missing=True)
        runner = whatif.SandboxRunner(sandbox_app, sandbox_image,
                                      fallback=lambda job: rollout_fn.remote.aio(job))
    backend = server.Backend(store, lambda run_id: run_match.spawn(run_id), runner, "modal")
    return server.create_app(backend)
