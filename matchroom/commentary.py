"""Analyst notes: templated by default, with a hook for an LLM (e.g. vLLM on a Modal GPU).

Set MATCHROOM_LLM_URL to any OpenAI-compatible /v1 base URL (a Modal vLLM
server works out of the box) and MATCHROOM_LLM_MODEL to the served model name.
If the call fails or is slow, we fall back to the template so the demo never stalls.
"""

from __future__ import annotations

import json
import os
import urllib.request

ANALYST_EVERY = 5  # minutes; also after every goal


def player_lines(snap: dict) -> str:
    rows = []
    for side in ("home", "away"):
        t = snap[side]
        for p in sorted((p for p in t["players"] if p["on_pitch"] and p.get("pct_of_season")),
                        key=lambda p: -p["fatigue"])[:4]:
            rows.append(f"{t['name']} #{p['num']} {p['name']}: fatigue {p['fatigue']:.0f}/100, "
                        f"running {p['pct_of_season']}% of season level, high-speed running "
                        f"{p.get('hsr_pct', '?')}%, sprints {p.get('sprint_pct', '?')}% of norm, "
                        f"risk {p['risk'] * 100:.0f}%")
    return "\n".join(rows)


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
        tired = sorted((p for p in t["players"] if p["on_pitch"] and p.get("pct_of_season")
                        and p["pct_of_season"] < 95),
                       key=lambda p: p["pct_of_season"])[:2]
        if tired:
            lines.append(f"{t['name']}'s biggest drop-off: " + ", ".join(
                f"#{p['num']} {p['name']} at {p['pct_of_season']}% of season running level"
                for p in tired) + ".")
    return " ".join(lines)


SYSTEM = ("You are a live football analyst for a coaching staff. From the match data, write "
          "exactly three lines, each starting with its label:\n"
          "FATIGUE: who is tiring and the evidence (running vs their season level).\n"
          "INJURY RISK: who is at risk and why (fatigue combined with sprint load), or 'none flagged'.\n"
          "TACTICS: how the teams are defending and who is creating threat, and what to change.\n"
          "One sentence per line. Use only names and numbers given in the data.")

# A callable(messages) -> str that runs the model. On Modal this is set to a GPU-backed
# vLLM class (see modal_app.py); locally MATCHROOM_LLM_URL can point at any
# OpenAI-compatible server. Neither set means templated notes only.
_llm_fn = None


def set_llm(fn, label: str):
    global _llm_fn, LLM_LABEL
    _llm_fn, LLM_LABEL = fn, label


LLM_LABEL = os.environ.get("MATCHROOM_LLM_MODEL", "LLM")


def _messages(prompt: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def _http_llm(messages: list[dict]) -> str | None:
    url = os.environ.get("MATCHROOM_LLM_URL")
    if not url:
        return None
    body = {"model": os.environ.get("MATCHROOM_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
            "messages": messages, "max_tokens": 180, "temperature": 0.7}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def llm_available() -> bool:
    return _llm_fn is not None or bool(os.environ.get("MATCHROOM_LLM_URL"))


def llm_text(prompt: str) -> str | None:
    """Blocking model call; returns None on any failure. Call it off the hot path."""
    try:
        text = (_llm_fn or _http_llm)(_messages(prompt))
        return text.strip().strip('"') or None if text else None
    except Exception as e:  # never let commentary break the match
        print(f"commentary LLM failed: {e!r}")
        return None


def prompt_for(snap: dict, recent: list[dict]) -> str:
    lines = [facts(snap), "Most fatigued players:\n" + player_lines(snap)]
    if recent:
        lines.append("Recent events: " + " | ".join(f"{int(e['t'] // 60)}' {e['text']}" for e in recent[-6:]))
    return "\n".join(lines)


def note(snap: dict) -> dict:
    """A templated note; the engine upgrades its text with the LLM in the background."""
    return {"t": snap["t"], "type": "analysis", "team": None,
            "text": facts(snap), "source": "template"}
