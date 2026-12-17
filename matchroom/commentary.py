"""Analyst notes: templated by default, with a hook for an LLM (e.g. vLLM on a Modal GPU).

Set MATCHROOM_LLM_URL to any OpenAI-compatible /v1 base URL (a Modal vLLM
server works out of the box) and MATCHROOM_LLM_MODEL to the served model name.
If the call fails or is slow, we fall back to the template so the demo never stalls.
"""

from __future__ import annotations

import json
import os
import urllib.request

ANALYST_EVERY = 10  # minutes


def facts(snap: dict) -> str:
    h, a = snap["home"], snap["away"]
    lines = [f"{snap['clock']}: {h['name']} {h['goals']}-{a['goals']} {a['name']}."]
    mom = snap["momentum"][-10:]
    if mom:
        he = sum(m["home_epv"] for m in mom)
        ae = sum(m["away_epv"] for m in mom)
        lead = h["name"] if he > ae else a["name"]
        lines.append(f"Over the last {len(mom)} min {lead} have added more threat "
                     f"(possession value {he:+.2f} v {ae:+.2f}).")
    for t in (h, a):
        if t["block"]:
            lines.append(f"{t['name']} are defending in a {t['block']}.")
        tired = sorted((p for p in t["players"] if p["on_pitch"] and p.get("pct_of_season")),
                       key=lambda p: p["pct_of_season"])[:2]
        if tired:
            lines.append(f"{t['name']}'s biggest drop-off: " + ", ".join(
                f"#{p['num']} {p['name']} at {p['pct_of_season']}% of season running level"
                for p in tired) + ".")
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


def analysis(snap: dict) -> dict:
    """An analyst note for the feed. LLM if configured, template otherwise."""
    f = facts(snap)
    text = _llm("Match facts: " + f + " What is the key tactical or fatigue story?")
    return {"t": snap["t"], "type": "analysis", "team": None,
            "text": text or f, "source": "llm" if text else "template"}
