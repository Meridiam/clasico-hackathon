"""Minute-by-minute football match simulator with per-player fatigue.

State is a plain JSON-serialisable dict so it can live in a Modal Dict, be
shipped into a Sandbox as an argument, or be streamed straight to the browser.
Pure standard library: no numpy, so a rollout Sandbox needs no extra packages.
"""

from __future__ import annotations

import copy
import math
import random

MATCH_MINUTES = 94  # includes typical stoppage time
PITCH_W, PITCH_H = 105.0, 68.0

# 4-3-3. Coordinates are for a team attacking left -> right, as pitch fractions.
FORMATION = [
    ("GK", 0.05, 0.50),
    ("DF", 0.22, 0.15), ("DF", 0.20, 0.38), ("DF", 0.20, 0.62), ("DF", 0.22, 0.85),
    ("MF", 0.40, 0.28), ("MF", 0.37, 0.50), ("MF", 0.40, 0.72),
    ("FW", 0.62, 0.20), ("FW", 0.66, 0.50), ("FW", 0.62, 0.80),
]
BENCH_POS = ["DF", "MF", "MF", "FW", "FW"]

# How hard each role runs (km/min at fatigue 0 is ~0.10 for an outfield player).
ROLE_RUN = {"GK": 0.45, "DF": 0.95, "MF": 1.10, "FW": 1.00}
ROLE_SPRINT = {"GK": 0.05, "DF": 0.8, "MF": 1.0, "FW": 1.3}

PRESS_LABEL = {0: "low block", 1: "mid block", 2: "high press"}

FIRST = ["Leo", "Marc", "Iker", "Dani", "Pau", "Raul", "Sergi", "Alex", "Jordi", "Nico",
         "Hugo", "Luis", "Ansu", "Pedro", "Fede", "Joao", "Toni", "Gavi", "Rodri", "Ferran",
         "Eder", "Jules", "Vini", "Fran", "Oscar", "Adri", "Ivan", "Mario", "Tomas", "Enzo"]
LAST = ["Vidal", "Ramos", "Torres", "Moreno", "Gil", "Navarro", "Romero", "Castro", "Ortega",
        "Rubio", "Molina", "Serrano", "Blanco", "Suarez", "Delgado", "Herrera", "Prieto",
        "Iglesias", "Medina", "Garrido", "Cortes", "Lozano", "Santos", "Pascual", "Vega"]


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def _make_player(rng: random.Random, pid: str, num: int, pos: str, bx: float, by: float,
                 on_pitch: bool) -> dict:
    return {
        "id": pid, "num": num, "pos": pos,
        "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
        "rating": rng.randint(72, 88),
        "stamina": round(rng.uniform(0.85, 1.15), 2),  # >1 tires slower
        "bx": bx, "by": by,                           # base (formation) position
        "x": bx, "y": by,                             # live position (fractions)
        "distance_km": 0.0, "sprints": 0, "fatigue": 0.0, "risk": 0.0,
        "on_pitch": on_pitch, "minutes": 0,
    }


def _make_team(rng: random.Random, side: str, name: str, color: str) -> dict:
    players = []
    nums = rng.sample(range(2, 30), 15)
    for i, (pos, bx, by) in enumerate(FORMATION):
        num = 1 if pos == "GK" else nums[i]
        # Make sure there's a recognisable #9 up top.
        if pos == "FW" and abs(by - 0.5) < 0.01:
            num = 9
        players.append(_make_player(rng, f"{side}{num}", num, pos, bx, by, True))
    used = {p["num"] for p in players}
    spare = [n for n in range(12, 40) if n not in used]
    for pos, num in zip(BENCH_POS, spare):
        bx, by = next((fx, fy) for fp, fx, fy in FORMATION if fp == pos)
        players.append(_make_player(rng, f"{side}{num}", num, pos, bx, by, False))
    return {"side": side, "name": name, "color": color, "press": 1, "subs_left": 5,
            "goals": 0, "shots": 0, "players": players}


def new_match(seed: int = 7) -> dict:
    rng = random.Random(seed)
    return {
        "minute": 0, "seed": seed, "ball": {"x": 0.5, "y": 0.5, "team": "home"},
        "possession": {"home": 0, "away": 0},
        "home": _make_team(rng, "home", "Blancos", "#f5f5f5"),
        "away": _make_team(rng, "away", "Azulgranas", "#3b5bdb"),
        "events": [],
        "finished": False,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def on_pitch(team: dict) -> list[dict]:
    return [p for p in team["players"] if p["on_pitch"]]


def fitness(p: dict) -> float:
    """Multiplier on a player's rating: 1.0 fresh, ~0.65 when spent."""
    return 1.0 - 0.35 * (p["fatigue"] / 100.0) ** 1.5


def _eff(players: list[dict], roles: tuple[str, ...]) -> float:
    ps = [p for p in players if p["pos"] in roles] or players
    return sum(p["rating"] * fitness(p) for p in ps) / len(ps)


def team_strength(team: dict) -> dict:
    ps = on_pitch(team)
    avg_fat = sum(p["fatigue"] for p in ps) / len(ps)
    return {
        "attack": _eff(ps, ("MF", "FW")),
        "defense": _eff(ps, ("GK", "DF", "MF")),
        "avg_fatigue": avg_fat,
    }


def find_player(state: dict, pid: str) -> tuple[dict, dict] | tuple[None, None]:
    for side in ("home", "away"):
        for p in state[side]["players"]:
            if p["id"] == pid:
                return state[side], p
    return None, None


def _event(state: dict, kind: str, side: str | None, text: str, pid: str | None = None):
    state["events"].append({"minute": state["minute"], "type": kind, "team": side,
                            "player": pid, "text": text})


# ---------------------------------------------------------------------------
# Interventions (shared by the live match and the what-if rollouts)
# ---------------------------------------------------------------------------

def best_sub_for(team: dict, out: dict) -> dict | None:
    bench = [p for p in team["players"] if not p["on_pitch"] and p["minutes"] == 0]
    if not bench:
        return None
    same = [p for p in bench if p["pos"] == out["pos"]]
    return max(same or bench, key=lambda p: p["rating"])


def make_sub(state: dict, side: str, out_id: str, in_id: str | None = None,
             log: bool = True) -> bool:
    team = state[side]
    out = next((p for p in team["players"] if p["id"] == out_id and p["on_pitch"]), None)
    if out is None or team["subs_left"] <= 0:
        return False
    if in_id:
        inc = next((p for p in team["players"] if p["id"] == in_id and not p["on_pitch"]
                    and p["minutes"] == 0), None)
    else:
        inc = best_sub_for(team, out)
    if inc is None:
        return False
    out["on_pitch"] = False
    inc["on_pitch"] = True
    inc["bx"], inc["by"], inc["x"], inc["y"] = out["bx"], out["by"], out["x"], out["y"]
    inc["pos"] = out["pos"]
    team["subs_left"] -= 1
    if log:
        _event(state, "sub", side,
               f"{team['name']} change: #{inc['num']} {inc['name']} on for "
               f"#{out['num']} {out['name']} (fatigue {out['fatigue']:.0f}).", inc["id"])
    return True


def set_press(state: dict, side: str, level: int, log: bool = True):
    level = max(0, min(2, int(level)))
    state[side]["press"] = level
    if log:
        _event(state, "tactic", side, f"{state[side]['name']} switch to a {PRESS_LABEL[level]}.")


def apply_intervention(state: dict, iv: dict | None, log: bool = True) -> bool:
    """iv examples: {"type": "sub", "team": "home", "out": "home9"}
                    {"type": "press", "team": "home", "level": 2}
                    {"type": "none"}"""
    if not iv or iv.get("type") in (None, "none"):
        return True
    if iv["type"] == "sub":
        return make_sub(state, iv["team"], iv["out"], iv.get("in"), log=log)
    if iv["type"] == "press":
        set_press(state, iv["team"], iv["level"], log=log)
        return True
    if iv["type"] == "multi":
        return all(apply_intervention(state, x, log=log) for x in iv["steps"])
    raise ValueError(f"unknown intervention {iv}")


def _auto_manager(state: dict, side: str, rng: random.Random, log: bool):
    """Simple AI manager: after 60', take off anyone over 72 fatigue."""
    team = state[side]
    if state["minute"] < 60 or team["subs_left"] <= 0:
        return
    tired = sorted((p for p in on_pitch(team) if p["fatigue"] > 72 and p["pos"] != "GK"),
                   key=lambda p: -p["fatigue"])
    if tired and rng.random() < 0.35:
        make_sub(state, side, tired[0]["id"], log=log)


# ---------------------------------------------------------------------------
# Stepping
# ---------------------------------------------------------------------------

def _update_players(state: dict, team: dict, attacking: bool, rng: random.Random):
    press = team["press"]
    for p in on_pitch(team):
        run = ROLE_RUN[p["pos"]] * (1 + 0.12 * press) * (0.75 + 0.25 * fitness(p))
        p["distance_km"] += 0.10 * run * rng.uniform(0.85, 1.15)
        lam = 0.22 * ROLE_SPRINT[p["pos"]] * (1 + 0.35 * press) * (1.15 if attacking else 0.9)
        sprints = 1 if rng.random() < lam else 0
        if rng.random() < lam * 0.25:
            sprints += 1
        p["sprints"] += sprints
        load = 0.36 + 0.6 * sprints + 0.15 * press
        if p["pos"] == "GK":
            load *= 0.3
        p["fatigue"] = min(100.0, p["fatigue"] + load / p["stamina"])
        # Soft-tissue injury risk proxy: fatigue x recent sprint load.
        p["risk"] = round(max(0.0, (p["fatigue"] - 45) / 55) * min(1.0, 0.4 + 0.6 * sprints), 3)
        p["minutes"] += 1
        # Positions for the pitch view: shift up the pitch when attacking.
        shift = 0.10 if attacking else -0.06
        shift += 0.04 * (press - 1)
        p["x"] = min(0.97, max(0.03, p["bx"] + shift + rng.uniform(-0.04, 0.04)))
        p["y"] = min(0.97, max(0.03, p["by"] + rng.uniform(-0.05, 0.05)))


def step(state: dict, rng: random.Random, log: bool = True, auto_home: bool = False) -> dict:
    """Advance one match minute in place. Returns the state."""
    if state["finished"]:
        return state
    state["minute"] += 1
    h, a = state["home"], state["away"]
    hs, as_ = team_strength(h), team_strength(a)

    # Possession: midfield quality + pressing, pressing costs more when tired.
    edge = (hs["attack"] - as_["attack"]) / 12 + 0.12 * (h["press"] - a["press"])
    p_home = 1 / (1 + math.exp(-edge))
    att_side = "home" if rng.random() < p_home else "away"
    state["possession"][att_side] += 1
    att, dfn = (h, a) if att_side == "home" else (a, h)
    ats, dts = (hs, as_) if att_side == "home" else (as_, hs)

    _update_players(state, att, True, rng)
    _update_players(state, dfn, False, rng)

    # Chance creation. A tired team that presses high leaves gaps behind it.
    ratio = ats["attack"] / dts["defense"]
    p_shot = 0.21 * ratio ** 3 * (1 + 0.12 * att["press"])
    if dfn["press"] == 2 and dts["avg_fatigue"] > 55:
        p_shot *= 1 + (dts["avg_fatigue"] - 55) / 60
    # Game state: trailing teams push and leading teams sit on it, more so late on.
    lead = att["goals"] - dfn["goals"]
    if lead:
        urgency = 0.5 + state["minute"] / MATCH_MINUTES
        p_shot *= (1 - 0.1 * urgency) if lead > 0 else (1 + 0.35 * urgency)
    # More goals are scored late in matches (open games, tired legs, subs).
    p_shot *= 0.75 + 0.6 * state["minute"] / MATCH_MINUTES
    bx = 0.75 if att_side == "home" else 0.25
    ball = {"x": bx + rng.uniform(-0.15, 0.15), "y": rng.uniform(0.15, 0.85), "team": att_side}

    if rng.random() < p_shot:
        shooters = [p for p in on_pitch(att) if p["pos"] in ("FW", "MF")]
        weights = [(3.0 if p["pos"] == "FW" else 1.0) * fitness(p) for p in shooters]
        shooter = rng.choices(shooters, weights)[0]
        att["shots"] += 1
        p_goal = 0.125 * (shooter["rating"] / 80) ** 2 * fitness(shooter) ** 2 / (dts["defense"] / 80)
        ball["x"] = 0.92 if att_side == "home" else 0.08
        if rng.random() < p_goal:
            att["goals"] += 1
            if log:
                _event(state, "goal", att_side,
                       f"GOAL! #{shooter['num']} {shooter['name']} scores for {att['name']}. "
                       f"{h['name']} {h['goals']}-{a['goals']} {a['name']}.", shooter["id"])
        elif log:
            _event(state, "shot", att_side,
                   f"Chance for {att['name']}: #{shooter['num']} {shooter['name']} shoots, no goal.",
                   shooter["id"])
    state["ball"] = ball

    if log:
        for team in (h, a):
            for p in on_pitch(team):
                if p["fatigue"] >= 70 and not p.get("_warned"):
                    p["_warned"] = True
                    _event(state, "fatigue", team["side"],
                           f"#{p['num']} {p['name']} ({team['name']}) is fading: fatigue "
                           f"{p['fatigue']:.0f}, {p['distance_km']:.1f} km, {p['sprints']} sprints.",
                           p["id"])

    _auto_manager(state, "away", rng, log)
    if auto_home:
        _auto_manager(state, "home", rng, log)
    if state["minute"] >= MATCH_MINUTES:
        state["finished"] = True
        if log:
            _event(state, "fulltime", None,
                   f"Full time: {h['name']} {h['goals']}-{a['goals']} {a['name']}.")
    return state


# ---------------------------------------------------------------------------
# Monte Carlo rollouts
# ---------------------------------------------------------------------------

def rollout_batch(state: dict, intervention: dict | None, n: int, seed: int) -> dict:
    """Play the rest of the match `n` times after applying `intervention`.

    Returns counts plus, for each remaining minute, how many rollouts had home
    ahead / level / behind. That gives the win-probability curve.
    """
    rng = random.Random(seed)
    base = copy.deepcopy(state)
    base["events"] = []
    ok = apply_intervention(base, intervention, log=False)
    start = base["minute"]
    span = MATCH_MINUTES - start
    ahead = [0] * (span + 1)
    level = [0] * (span + 1)
    res = {"home": 0, "draw": 0, "away": 0}
    goals_for = goals_against = 0
    for _ in range(n):
        s = copy.deepcopy(base)
        diff = s["home"]["goals"] - s["away"]["goals"]
        ahead[0] += diff > 0
        level[0] += diff == 0
        i = 0
        while not s["finished"]:
            step(s, rng, log=False, auto_home=True)
            i += 1
            diff = s["home"]["goals"] - s["away"]["goals"]
            ahead[i] += diff > 0
            level[i] += diff == 0
        res["home" if diff > 0 else "away" if diff < 0 else "draw"] += 1
        goals_for += s["home"]["goals"] - state["home"]["goals"]
        goals_against += s["away"]["goals"] - state["away"]["goals"]
    return {"n": n, "valid": ok, "start_minute": start, "results": res,
            "ahead": ahead, "level": level,
            "goals_for": goals_for, "goals_against": goals_against}


def merge_batches(batches: list[dict]) -> dict:
    """Combine rollout_batch outputs into probabilities and a curve."""
    if not batches:
        return {}
    n = sum(b["n"] for b in batches)
    span = len(batches[0]["ahead"])
    res = {k: sum(b["results"][k] for b in batches) for k in ("home", "draw", "away")}
    ahead = [sum(b["ahead"][i] for b in batches) / n for i in range(span)]
    level = [sum(b["level"][i] for b in batches) / n for i in range(span)]
    return {
        "n": n, "valid": all(b["valid"] for b in batches),
        "start_minute": batches[0]["start_minute"],
        "p_win": res["home"] / n, "p_draw": res["draw"] / n, "p_loss": res["away"] / n,
        "xg_for": sum(b["goals_for"] for b in batches) / n,
        "xg_against": sum(b["goals_against"] for b in batches) / n,
        "curve_ahead": [round(x, 4) for x in ahead],
        "curve_level": [round(x, 4) for x in level],
    }


# ---------------------------------------------------------------------------
# Suggested what-ifs for the UI
# ---------------------------------------------------------------------------

def suggest_whatifs(state: dict, side: str = "home") -> list[dict]:
    team = state[side]
    ps = [p for p in on_pitch(team) if p["pos"] != "GK"]
    out = [{"label": "Hold: no change", "iv": {"type": "none"}}]
    if team["subs_left"] > 0:
        nine = next((p for p in ps if p["num"] == 9), None)
        tired = sorted(ps, key=lambda p: -p["fatigue"])
        picks = ([nine] if nine else []) + [p for p in tired if p is not nine][:2]
        for p in picks:
            inc = best_sub_for(team, p)
            if inc:
                out.append({"label": f"Sub #{p['num']} {p['name'].split()[-1]} "
                                     f"(fatigue {p['fatigue']:.0f}) for #{inc['num']}",
                            "iv": {"type": "sub", "team": side, "out": p["id"]}})
    for lvl in (2, 0):
        if lvl != team["press"]:
            out.append({"label": f"Switch to {PRESS_LABEL[lvl]}",
                        "iv": {"type": "press", "team": side, "level": lvl}})
    return out


def public_view(state: dict, last_events: int = 30) -> dict:
    """Trimmed state for the browser."""
    v = copy.deepcopy(state)
    v["events"] = state["events"][-last_events:]
    for side in ("home", "away"):
        t = v[side]
        for p in t["players"]:
            p.pop("_warned", None)
            p["fatigue"] = round(p["fatigue"], 1)
            p["distance_km"] = round(p["distance_km"], 2)
            p["x"], p["y"] = round(p["x"], 3), round(p["y"], 3)
        t["strength"] = {k: round(x, 1) for k, x in team_strength(state[side]).items()}
    return v
