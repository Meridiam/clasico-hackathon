"""Commentary: templated by default, with a hook for an LLM (e.g. vLLM on a Modal GPU).

Set MATCHROOM_LLM_URL to any OpenAI-compatible /v1 base URL (a Modal vLLM
server works out of the box) and MATCHROOM_LLM_MODEL to the served model name.
If the call fails or is slow, we fall back to the template so the demo never stalls.
"""

from __future__ import annotations

import json
import os
import urllib.request

from . import sim

ANALYST_EVERY = 10  # minutes


def _fatigue_line(state: dict) -> str:
    bits = []
    for side in ("home", "away"):
        t = state[side]
        ps = [p for p in sim.on_pitch(t) if p["pos"] != "GK"]
        top = max(ps, key=lambda p: p["fatigue"])
        avg = sum(p["fatigue"] for p in ps) / len(ps)
        bits.append(f"{t['name']} average fatigue {avg:.0f}, most tired #{top['num']} "
                    f"{top['name']} at {top['fatigue']:.0f}")
    return "; ".join(bits) + "."


def templated_analysis(state: dict) -> str:
    h, a = state["home"], state["away"]
    poss = state["possession"]
    tot = max(1, poss["home"] + poss["away"])
    hp = 100 * poss["home"] / tot
    hs, as_ = sim.team_strength(h), sim.team_strength(a)
    lines = [f"{state['minute']}': {h['name']} {h['goals']}-{a['goals']} {a['name']}, "
             f"{hp:.0f}% possession for {h['name']}. {_fatigue_line(state)}"]
    for t, ts, os_ in ((h, hs, as_), (a, as_, hs)):
        if t["press"] == 2 and ts["avg_fatigue"] > 55:
            lines.append(f"{t['name']} are still pressing high on tired legs; space is opening behind them.")
        if ts["attack"] > os_["defense"] + 4:
            lines.append(f"{t['name']}'s front line has the edge right now.")
    return " ".join(lines)


def _llm(prompt: str) -> str | None:
    url = os.environ.get("MATCHROOM_LLM_URL")
    if not url:
        return None
    body = {
        "model": os.environ.get("MATCHROOM_LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507"),
        "messages": [
            {"role": "system", "content": "You are a sharp football tactics analyst. "
                                          "Two sentences max, grounded only in the data given."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 120, "temperature": 0.6,
    }
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=4) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def analysis(state: dict) -> dict:
    """An analyst note for the feed. LLM if configured, template otherwise."""
    facts = templated_analysis(state)
    text = _llm("Match facts: " + facts + " What is the key tactical or fatigue story?")
    return {"minute": state["minute"], "type": "analysis", "team": None, "player": None,
            "text": text or facts, "source": "llm" if text else "template"}
