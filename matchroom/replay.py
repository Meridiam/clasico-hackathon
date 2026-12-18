"""Live view of a real match: tracking replay, fatigue vs season baseline, tactics.

`Replay.snapshot(t)` returns everything the dashboard needs at match second `t`,
using only data up to `t`, as if the match were live. `Replay.to_sim_state(t)`
seeds the Monte Carlo simulator from the real paused match.
"""

from __future__ import annotations

import bisect
import gzip
import json
import os
from functools import lru_cache
from pathlib import Path

from . import sim

REPLAY_DIR = Path(__file__).resolve().parent / "replays"
DEFAULT_MATCH = int(os.environ.get("MATCHROOM_MATCH", "1996435"))

SIM_FATIGUE_SCALE = 0.6
RECENT_MIN = 10          # window for "current" intensity
FLAG_DROP = 0.15         # flag when running this far below season level
BLOCK_LABEL = {"high_block": "high press", "medium_block": "mid block", "low_block": "low block"}
BLOCK_PRESS = {"high_block": 2, "medium_block": 1, "low_block": 0}

# Formation slots for the simulator's own (unused for real data) pitch layout.
SLOT = {"GK": (0.05, 0.5), "DF": (0.22, 0.5), "MF": (0.40, 0.5), "FW": (0.62, 0.5)}


def _mmss(t: float) -> str:
    return f"{int(t // 60)}'"


class Replay:
    def __init__(self, match_id: int = DEFAULT_MATCH):
        with gzip.open(REPLAY_DIR / f"{match_id}.replay.json.gz", "rt") as f:
            d = json.load(f)
        self.d = d
        self.match_id = match_id
        self.players = d["players"]
        self.frames = d["frames"]
        self.frame_t = [fr[0] for fr in self.frames]
        self.start_t, self.end_t = d["start_t"], d["end_t"]
        self.cal = d["calibration"]
        self.n_min = len(d["momentum"])
        self._cum = self._cumulative()
        self.timeline = self._build_timeline()

    # ------------------------------------------------------------------ metrics

    def _cumulative(self):
        """cum[i][m] = totals over minutes < m, plus minutes-with-data count."""
        out = []
        for p in self.players:
            rows = self.d["per_minute"][str(p["i"])]
            acc = [[0.0, 0.0, 0.0, 0, 0]]  # dist, hsr, sprint_dist, sprints, minutes
            for r in rows:
                a = acc[-1]
                acc.append(a if r is None else
                           [a[0] + r[0], a[1] + r[1], a[2] + r[2], a[3] + r[3], a[4] + 1])
            out.append(acc)
        return out

    def on_pitch(self, p: dict, t: float) -> bool:
        return p["start"] is not None and p["start"] <= t and (p["end"] is None or t < p["end"])

    def player_metrics(self, p: dict, t: float) -> dict:
        m = min(int(t // 60), self.n_min)
        acc = self._cum[p["i"]]
        now = acc[m]
        lo = acc[max(0, m - RECENT_MIN)]
        mins = now[4]
        rmins = now[4] - lo[4]
        b = p["baseline"]
        out = {"minutes": mins, "distance_km": round(now[0] / 1000, 2), "sprints": now[3],
               "hsr_m": round(now[1]), "fatigue": 0.0, "risk": 0.0, "pct_of_season": None,
               "flag": False}
        if p["pos"] == "GK" or mins == 0:
            out["fatigue"] = round(10 * mins / 90, 1)
            return out
        # Need a few minutes before the recent rate means anything.
        if rmins >= 4:
            r_dist = (now[0] - lo[0]) / rmins / (b["m_per_min"] * self.cal["m_per_min"])
            r_hsr = (now[1] - lo[1]) / rmins / max(0.5, b["hsr_per_min"] * self.cal["hsr_per_min"])
            r_spr = (now[3] - lo[3]) / rmins / max(0.01, b["sprints_per_min"] * self.cal["sprints_per_min"])
            intensity = 0.65 * r_dist + 0.35 * min(r_hsr, 1.4)
            drop = max(0.0, 1.0 - intensity)
            fatigue = min(100.0, 30 * mins / 90 + 220 * drop)
            out.update(fatigue=round(fatigue, 1), pct_of_season=round(100 * r_dist),
                       hsr_pct=round(100 * r_hsr), sprint_pct=round(100 * r_spr))
            out["flag"] = mins >= 15 and r_dist < 1 - FLAG_DROP and fatigue >= 50
            # Risk proxy: fatigued legs still being asked to sprint a lot.
            out["risk"] = round(max(0.0, min(1.0, (fatigue - 40) / 50)) *
                                min(1.0, 0.35 + 0.45 * r_spr), 3)
        else:
            out["fatigue"] = round(30 * mins / 90, 1)
        return out

    def block_share(self, side: str, t: float, window: int = 10) -> dict:
        m = int(t // 60)
        tot = {}
        for mm in range(max(0, m - window), m):
            b = self.d["blocks"][mm] if mm < len(self.d["blocks"]) else None
            if b:
                for k, v in b[side].items():
                    tot[k] = tot.get(k, 0) + v
        s = sum(tot.get(k, 0) for k in BLOCK_LABEL)
        return {k: (tot.get(k, 0) / s if s else 0) for k in BLOCK_LABEL}

    def dominant_block(self, side: str, t: float) -> str | None:
        sh = self.block_share(side, t, 10)
        if not any(sh.values()):
            return None
        k = max(sh, key=sh.get)
        # A high block that's even a third of out-of-possession time is notable.
        if sh["high_block"] >= 0.33:
            k = "high_block"
        return k

    def score(self, t: float) -> tuple[int, int]:
        h = sum(1 for e in self.d["events"] if e["type"] == "goal" and e["t"] <= t and e["team"] == "home")
        a = sum(1 for e in self.d["events"] if e["type"] == "goal" and e["t"] <= t and e["team"] == "away")
        return h, a

    # ---------------------------------------------------------------- timeline

    def _name(self, pid):
        p = next((p for p in self.players if p["id"] == pid), None)
        return f"#{p['num']} {p['name']}" if p else "?"

    def _build_timeline(self) -> list[dict]:
        d = self.d
        tl = [{"t": self.start_t, "type": "kickoff", "team": None,
               "text": f"Kick-off: {d['home']['name']} v {d['away']['name']} (real match, "
                       f"{d['date'][:10]}). Replaying SkillCorner tracking."}]
        hn, an = d["home"]["name"], d["away"]["name"]
        team_name = {"home": hn, "away": an}
        for e in d["events"]:
            if e["type"] == "goal":
                h, a = self.score(e["t"])
                tl.append({"t": e["t"], "type": "goal", "team": e["team"],
                           "text": f"GOAL! {e['player_name']} scores for {team_name[e['team']]}. "
                                   f"{hn} {h}-{a} {an}."})
            else:
                tl.append({"t": e["t"], "type": "shot", "team": e["team"],
                           "text": f"Shot from {e['player_name']} ({team_name[e['team']]})."})
        taken = set()
        for p in sorted(self.players, key=lambda p: (p["start"] or 0, p["num"])):
            if p["start"] and p["start"] > 0:
                off = next((q for q in self.players if q["side"] == p["side"] and q["end"]
                            and abs(q["end"] - p["start"]) < 2 and q["id"] not in taken), None)
                if off:
                    taken.add(off["id"])
                tl.append({"t": p["start"], "type": "sub", "team": p["side"],
                           "text": f"{team_name[p['side']]} change: #{p['num']} {p['name']} on"
                                   + (f" for #{off['num']} {off['name']}." if off else ".")})
        # Fatigue flags: first minute each player drops 15% below season level.
        for p in self.players:
            if p["pos"] == "GK" or p["start"] is None:
                continue
            for m in range(15, self.n_min + 1):
                t = m * 60.0
                if not self.on_pitch(p, t - 1):
                    continue
                pm = self.player_metrics(p, t)
                if pm["flag"]:
                    tl.append({"t": t, "type": "fatigue", "team": p["side"], "player": p["id"],
                               "text": f"FATIGUE · #{p['num']} {p['name']} ({team_name[p['side']]}): "
                                       f"over the last {RECENT_MIN} min he's covering {pm['pct_of_season']}% of "
                                       f"his season metres per minute and {pm.get('hsr_pct', 0)}% of his "
                                       f"high-speed running. A sustained drop like this after {pm['minutes']} min "
                                       f"is the typical sign of tiring legs. "
                                       f"Fatigue score {pm['fatigue']:.0f}/100."})
                    break
        # Injury-risk alerts: first minute a player's risk proxy crosses 0.6.
        for p in self.players:
            if p["pos"] == "GK" or p["start"] is None:
                continue
            for m in range(15, self.n_min + 1):
                t = m * 60.0
                if not self.on_pitch(p, t - 1):
                    continue
                pm = self.player_metrics(p, t)
                if pm["risk"] > 0.6:
                    tl.append({"t": t, "type": "risk", "team": p["side"], "player": p["id"],
                               "text": f"INJURY RISK · #{p['num']} {p['name']} ({team_name[p['side']]}): "
                                       f"fatigue {pm['fatigue']:.0f}/100 (running at {pm['pct_of_season']}% "
                                       f"of his season level) yet still sprinting at {pm.get('sprint_pct', 0)}% "
                                       f"of his normal rate ({pm['sprints']} sprints so far). Max-speed "
                                       f"efforts on tired legs are the classic hamstring-strain pattern; "
                                       f"consider taking him off."})
                    break
        # Tactics: when a team's dominant defensive block changes.
        for side in ("home", "away"):
            last = None
            for m in range(10, self.n_min, 5):
                blk = self.dominant_block(side, m * 60.0)
                if blk and blk != last:
                    if last is not None:
                        sh = self.block_share(side, m * 60.0, 10)
                        other = "away" if side == "home" else "home"
                        mom = self.d["momentum"][max(0, m - 10):m]
                        own = sum(r[0 if side == "home" else 1] for r in mom)
                        opp = sum(r[1 if side == "home" else 0] for r in mom)
                        h, a = self.score(m * 60.0)
                        diff = (h - a) if side == "home" else (a - h)
                        why = ("protecting a lead" if diff > 0 else "chasing the game" if diff < 0
                               else "with the score level")
                        tl.append({"t": m * 60.0, "type": "tactic", "team": side,
                                   "text": f"TACTICS · {team_name[side]} have moved from a {BLOCK_LABEL[last]} "
                                           f"to a {BLOCK_LABEL[blk]} out of possession, {why}: "
                                           f"{sh[blk] * 100:.0f}% of their defending in the last 10 min. "
                                           f"Threat created in that spell: {team_name[side]} {own:+.2f} v "
                                           f"{team_name[other]} {opp:+.2f} (possession value)."})
                    last = blk
        tl.sort(key=lambda e: e["t"])
        return tl

    # ------------------------------------------------------------------ views

    def momentum(self, t: float, span: int = 30) -> list[dict]:
        m = int(t // 60)
        out = []
        for mm in range(max(0, m - span), m):
            r = self.d["momentum"][mm]
            out.append({"minute": mm, "home_epv": r[0], "away_epv": r[1],
                        "home_press": r[2], "away_press": r[3]})
        return out

    def frame_at(self, t: float):
        k = max(0, bisect.bisect_right(self.frame_t, t) - 1)
        return self.frames[k]

    def snapshot(self, t: float, events: int = 40) -> dict:
        t = max(self.start_t, min(t, self.end_t))
        fr = self.frame_at(t)
        pos = {i: (x, y) for i, x, y in fr[5]}
        h, a = self.score(t)
        teams = {}
        for side in ("home", "away"):
            info = self.d[side]
            plist = []
            for p in self.players:
                if p["side"] != side:
                    continue
                met = self.player_metrics(p, t)
                xy = pos.get(p["i"])
                plist.append({
                    "id": p["id"], "num": p["num"], "name": p["name"], "pos": p["pos"],
                    "role": p["role"], "on_pitch": self.on_pitch(p, t),
                    "used": p["start"] is not None and p["start"] <= t,
                    "x": xy[0] if xy else None, "y": xy[1] if xy else None,
                    "baseline_source": p["baseline"]["source"], **met,
                })
            blk = self.dominant_block(side, t)
            teams[side] = {"name": info["name"], "color": info["color"],
                           "number_color": info["number_color"], "goals": h if side == "home" else a,
                           "block": BLOCK_LABEL.get(blk) if blk else None,
                           "players": plist}
        ev = [e for e in self.timeline if e["t"] <= t]
        return {
            "t": t, "minute": int(t // 60), "clock": _mmss(t), "period": fr[1],
            "finished": t >= self.end_t,
            "ball": {"x": fr[2], "y": fr[3], "poss": fr[4]},
            "pitch": self.d["pitch"],
            "home": teams["home"], "away": teams["away"],
            "events": ev[-events:],
            "momentum": self.momentum(t),
            "final": {"home": self.d["home"]["score"], "away": self.d["away"]["score"]},
            "credit": self.d["credit"],
        }

    def key_moments(self) -> list[dict]:
        """Good places to jump to in a demo."""
        out = [{"label": "Kick-off", "minute": 0}]
        goals = [e for e in self.timeline if e["type"] == "goal"]
        if goals:
            out.append({"label": f"Just before the first goal ({int(goals[0]['t'] // 60)}')",
                        "minute": max(0, int(goals[0]["t"] // 60) - 2)})
        flags = sorted(e["t"] for e in self.timeline if e["type"] == "fatigue")
        if len(flags) >= 4:
            m = int(flags[3] // 60)
            out.append({"label": f"Legs going: 4 players flagged ({m}')", "minute": m})
        if len(goals) >= 3:
            g = goals[-2]
            out.append({"label": f"Before a late goal ({int(g['t'] // 60)}')",
                        "minute": max(0, int(g["t"] // 60) - 4)})
        return out

    # -------------------------------------------------------------- what-ifs

    def to_sim_state(self, t: float) -> dict:
        """Seed the simulator with the real match at second t."""
        minute = min(sim.MATCH_MINUTES - 1, int(t // 60))
        h, a = self.score(t)
        state = {"minute": minute, "seed": self.match_id, "ball": {"x": 0.5, "y": 0.5, "team": "home"},
                 "possession": {"home": 0, "away": 0}, "events": [], "finished": False}
        for side, goals in (("home", h), ("away", a)):
            info = self.d[side]
            used_subs = sum(1 for p in self.players if p["side"] == side and p["start"] and 0 < p["start"] <= t)
            blk = self.dominant_block(side, t) or "medium_block"
            players = []
            for p in self.players:
                if p["side"] != side:
                    continue
                met = self.player_metrics(p, t)
                psv = p["baseline"].get("psv99") or 27.5
                bx, by = SLOT[p["pos"]]
                players.append({
                    "id": str(p["id"]), "num": p["num"], "pos": p["pos"], "name": p["name"],
                    # No ratings in the data: a small pace bonus from season top speed.
                    "rating": round(78 + max(-4, min(4, (psv - 27.5) * 1.5))),
                    "stamina": 1.0, "bx": bx, "by": by, "x": bx, "y": by,
                    "distance_km": met["distance_km"], "sprints": met["sprints"],
                    # Our fatigue score is tuned to flag players; the sim's scale is
                    # gentler (a 100 there is a player who's completely spent).
                    "fatigue": round(SIM_FATIGUE_SCALE * met["fatigue"], 1), "risk": met["risk"],
                    "on_pitch": self.on_pitch(p, t),
                    # Anyone who has already played can't come back on.
                    "minutes": max(met["minutes"], 1 if (p["start"] is not None and p["start"] <= t) else 0),
                })
            state[side] = {"side": side, "name": info["name"], "color": info["color"],
                           "press": BLOCK_PRESS[blk], "subs_left": max(0, 5 - used_subs),
                           "goals": goals, "shots": 0, "players": players}
        return state

    def actual_curve(self, t: float) -> dict:
        """What really happened after t: home-minus-away goal difference per minute."""
        m0 = min(sim.MATCH_MINUTES - 1, int(t // 60))
        diffs = []
        for m in range(m0, sim.MATCH_MINUTES + 1):
            tt = self.end_t if m == sim.MATCH_MINUTES else (m + 1) * 60.0
            h, a = self.score(tt)
            diffs.append(h - a)
        return {"start_minute": m0, "diff": diffs,
                "final": {"home": self.d["home"]["score"], "away": self.d["away"]["score"]}}

    def suggest_whatifs(self, t: float, side: str = "home") -> list[dict]:
        state = self.to_sim_state(t)
        team = state[side]
        out = [{"label": "Hold: no change", "iv": {"type": "none"}}]
        if team["subs_left"] > 0:
            ps = [p for p in sim.on_pitch(team) if p["pos"] != "GK"]
            for p in sorted(ps, key=lambda p: -p["fatigue"])[:3]:
                inc = sim.best_sub_for(team, p)
                if inc:
                    out.append({"label": f"Sub #{p['num']} {p['name']} (fatigue {p['fatigue'] / SIM_FATIGUE_SCALE:.0f}) "
                                         f"for #{inc['num']} {inc['name']}",
                                "iv": {"type": "sub", "team": side, "out": p["id"], "in": inc["id"]}})
        for lvl in (2, 0):
            if lvl != team["press"]:
                out.append({"label": f"Switch to {sim.PRESS_LABEL[lvl]}",
                            "iv": {"type": "press", "team": side, "level": lvl}})
        return out


@lru_cache(maxsize=4)
def load(match_id: int = DEFAULT_MATCH) -> Replay:
    return Replay(match_id)
