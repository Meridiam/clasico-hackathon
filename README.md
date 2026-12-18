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

## How it maps to Modal's brief

| Modal's step | What we do | Where |
| --- | --- | --- |
| **Take in the feed** (a job that steps your simulation or polls a feed) | `run_match`, a Modal Function, steps a real SkillCorner match forward every half second (10x speed by default) | `modal_app.run_match`, `matchroom/engine.py` |
| **Keep the match state** (events in a Queue, per-player numbers in a Dict) | Goals, shots, subs, fatigue flags, injury-risk alerts, tactics shifts and LLM notes go into the `matchroom-events` Queue; per-player numbers and the live snapshot sit in the `matchroom-state` Dict | `matchroom/engine.py` (`ModalStore`) |
| **Turn it into insights** (an LLM you serve yourself) | Qwen2.5-3B-Instruct on vLLM on a Modal L4 writes live tactical commentary; fatigue vs season baseline, injury-risk and tactics signals come from the tracking | `modal_app.Commentator`, `matchroom/commentary.py`, `matchroom/replay.py` |
| **Show it live** (FastAPI streaming) | `/api/stream` pushes each snapshot plus the new Queue events to the dashboard; `/api/whatif` streams results as they land | `matchroom/server.py` |
| **Plus: Sandboxes** | "What if?" fans out each batch of rest-of-match simulations into its own Modal Sandbox | `matchroom/whatif.py` (`SandboxRunner`) |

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

## Live commentary from an LLM on a Modal GPU

On Modal, `Commentator` serves `Qwen/Qwen2.5-3B-Instruct` with vLLM on an L4 GPU. Every 5
match minutes and right after each goal, the replay loop sends it the live facts (score,
possession value, defensive blocks, who's dropping off their season running level, recent
events) and it writes a short tactical note for the feed (marked ✦ with the model name).

- A templated note is posted instantly and upgraded in place when the model answers, so the
  replay never waits on the GPU. The first note after a cold start takes a minute or two
  while the model loads.
- `MATCHROOM_GPU_LLM=0 modal serve modal_app.py` turns the GPU off (templated notes only).
  `MATCHROOM_LLM_MODEL` and `MATCHROOM_LLM_GPU` change the model and GPU.
- Locally, set `MATCHROOM_LLM_URL` to any OpenAI-compatible `/v1` endpoint to get the same
  notes; without it you get templated notes.

## Two-minute demo path

1. Click **Legs going: 4 players flagged (56')**. The replay jumps there and pauses; orange
   rings and the feed show who's running 15%+ below their season level.
2. Switch **Manage** to Adelaide United and click **What if subbed?** on a tired player (or
   **Pause & simulate** for hold / subs / press higher / sit deeper). The rollouts fan out
   (Sandboxes on Modal) and the curves fill in live.
3. The white dotted line shows what really happened. Resume to watch it play out, with the
   GPU commentator calling it.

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
