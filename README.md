# What-If Match Room

A live football match you can pause to ask "what if?". A Python simulator plays the
match minute by minute and tracks every player's distance, sprints, fatigue and injury
risk. When you pause and ask "sub #9?" or "press higher?", the backend fans out
thousands of Monte Carlo rollouts of the rest of the match in parallel and draws
win-probability curves for each option as the results stream in.

Built for the Modal hackathon: the match state lives in a Modal Dict, the match loop runs
as a Modal Function, and the what-if fan-out runs each rollout batch in its own Modal
Sandbox.

## Run it locally (no Modal account needed)

```bash
pip install -r requirements.txt
python -m matchroom.server
# open http://localhost:8000
```

Locally the what-if rollouts run on a process pool, so the whole demo works offline.

## Run it on Modal

```bash
pip install -r requirements.txt
modal setup                      # once
modal serve modal_app.py         # dev URL with hot reload
modal deploy modal_app.py        # stable URL
```

Set `MATCHROOM_FANOUT=map` before `modal serve`/`deploy` to fan out with `rollout_fn.map`
instead of Sandboxes (handy if Sandbox start-up is slow on the day).

## How it fits together

```
browser ──SSE──> web (FastAPI, modal_app.web)
                  │  reads/writes
                  ▼
           Modal Dict "matchroom-state"  <── run_match (steps the sim every N seconds)
           Modal Queue "matchroom-commands" ──> run_match (subs, tactic changes)
                  │
   POST /api/whatif ──> N Sandboxes, each: python -m matchroom.rollout_cli <job>
                        results stream back as each batch finishes
```

| File | What it does |
| --- | --- |
| `matchroom/sim.py` | The simulator. Plain-dict state, per-player fatigue and risk, interventions, `rollout_batch`. Standard library only. |
| `matchroom/whatif.py` | Splits rollouts into batches and runs them via `LocalRunner`, `SandboxRunner` or `MapRunner`, streaming merged results. |
| `matchroom/engine.py` | The live match loop against a small store interface (in-memory locally, Dict + Queue on Modal). |
| `matchroom/commentary.py` | Templated analyst notes every 10 minutes, with an LLM hook. |
| `matchroom/server.py` | FastAPI app: dashboard, SSE state stream, controls, what-if stream. |
| `matchroom/static/index.html` | Single page: pitch, commentary feed, what-if panel, squad fatigue table. |
| `modal_app.py` | Modal wiring. |

## Plugging in an LLM

Commentary is templated for now. To use a model, serve any OpenAI-compatible endpoint
(for example Modal's vLLM example on a GPU) and set:

```bash
export MATCHROOM_LLM_URL=https://<your-vllm-endpoint>/v1
export MATCHROOM_LLM_MODEL=<served model name>
```

Analyst notes then come from the model (marked ✦ in the feed). If the call fails or takes
over 4 seconds, the template is used, so the demo never stalls. On Modal, pass these via
`env=` or a Secret on the `run_match` function.

## Model notes and knobs

- One tick is one match minute. Fatigue rises with minutes, sprints and pressing, and is
  scaled by each player's stamina. A player's effective rating drops up to 35% when spent.
- Pressing high wins possession and creates more chances, but burns legs, and a tired team
  pressing high concedes more chances on the counter.
- The away side has a simple AI manager that subs tired players after 60'. In rollouts the
  home side gets the same AI, so "Hold" means "no change now", not "no changes ever".
- Calibrated to roughly 2.6 goals, 21 shots and about 11 km per outfield player per match.
- Risk is a simple fatigue × sprint-load proxy, not a medical model.
