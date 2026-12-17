# What-If Match Room

A real football match, replayed live from SkillCorner broadcast tracking, that you can
pause to ask "what if?". Every player's running is compared with their own season
average to flag fatigue as it happens. When you pause and ask "sub the left back?" or
"press higher?", the backend seeds a match simulator with the real paused state, fans out
thousands of Monte Carlo rollouts of the rest of the match in parallel, and draws
win-probability curves for each option as results stream in, with what actually happened
overlaid.

Default match: Sydney FC 4-1 Adelaide United (A-League, 1 Feb 2025), match id 1996435.

Built for the Modal hackathon: the live snapshot lives in a Modal Dict, the replay loop
runs as a Modal Function, and the what-if fan-out runs each rollout batch in its own Modal
Sandbox.

Data: [SkillCorner Open Data](https://github.com/SkillCorner/opendata) (MIT licence).

## Run it locally (no Modal account needed)

```bash
pip install -r requirements.txt
python -m matchroom.server
# open http://localhost:8000
```

Locally the what-if rollouts run on a process pool, so the whole demo works offline.
The processed replay for the default match is committed (`matchroom/replays/`), so there's
nothing to download. To add another of the 10 open-data matches:

```bash
python -m matchroom.prepare 2015213      # downloads ~90 MB of tracking into data/raw/
MATCHROOM_MATCH=2015213 python -m matchroom.server
```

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
           Modal Dict "matchroom-state"  <── run_match (advances the replay clock, publishes snapshots)
           Modal Queue "matchroom-commands" ──> run_match (seek)
                  │
   POST /api/whatif ──> N Sandboxes, each: python -m matchroom.rollout_cli <job>
                        results stream back as each batch finishes
```

| File | What it does |
| --- | --- |
| `matchroom/prepare.py` | Downloads a SkillCorner match and builds the compact replay: 2 fps positions, per-minute running per player (distance, high-speed running, sprints), shots and goals, possession value, defensive blocks, season baselines. |
| `matchroom/replay.py` | Live view at any match second using only data up to then: fatigue vs season baseline, risk flag, tactics shifts, momentum. Also seeds the simulator from the real state and reports what actually happened next. |
| `matchroom/sim.py` | The rest-of-match simulator. Plain-dict state, per-player fatigue, interventions, `rollout_batch`. Standard library only. |
| `matchroom/whatif.py` | Splits rollouts into batches and runs them via `LocalRunner`, `SandboxRunner` or `MapRunner`, streaming merged results. |
| `matchroom/engine.py` | The replay loop against a small store interface (in-memory locally, Dict + Queue on Modal). |
| `matchroom/commentary.py` | Templated analyst notes every 10 minutes, with an LLM hook. |
| `matchroom/server.py` | FastAPI app: dashboard, SSE state stream, controls, what-if stream. |
| `matchroom/static/index.html` | Single page: tracking replay, momentum strip, commentary feed, what-if panel, squad fatigue table. |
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

## How fatigue is measured

- From the 10 fps tracking we compute each player's running per minute: distance, high-speed
  running (19.8 to 25.2 km/h) and sprints (above 25.2 km/h for at least a second), after
  smoothing positions to strip broadcast-tracking jitter.
- Each player's baseline is their per-minute average from SkillCorner's season physical
  aggregates (league position-group average if they aren't in it).
- Our tracking pipeline reads systematically differently from SkillCorner's own, so one
  calibration factor per metric (the median full-match ratio across outfield players) is
  applied to the baselines. This is a match-wide constant, not per player.
- **Fatigue** blends minutes played with how far the player's last 10 minutes have dropped
  below their calibrated season level. The feed flags anyone 15% or more below it.
- **Risk** is a proxy: fatigue combined with recent sprint load relative to the player's
  norm. It isn't a medical model.
- Out-of-possession phases of play (high, mid or low block) drive the tactics notes and
  set the simulator's pressing level.

## What-if model notes

- The simulator starts from the real minute, score, players on the pitch, bench, subs used
  and each player's measured fatigue. Ratings aren't in the data, so every player starts at
  78 with a small pace bonus from season top speed.
- One tick is one match minute. Fatigue keeps rising with minutes, sprints and pressing, and
  a spent player's effective rating drops up to 35%. Pressing high creates more chances but
  burns legs; a tired team pressing high concedes more on the counter.
- In rollouts both sides get a simple AI manager that subs tired players after 60', so
  "Hold" means "no change now", not "no changes ever".
- The sim plays to 90'; stoppage-time goals count at 90' in the "actual" line.
