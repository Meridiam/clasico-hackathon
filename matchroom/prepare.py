"""Turn a SkillCorner open-data match into a compact replay file.

    python -m matchroom.prepare 1996435

Downloads the match (about 90 MB of tracking) from github.com/SkillCorner/opendata
into data/raw/, then writes matchroom/replays/<id>.replay.json.gz (a few MB), which is all the app
needs at runtime. The default match's replay file is committed, so you only need this
to add another match.

Data: SkillCorner Open Data (A-League 2024/25), MIT licence, https://skillcorner.com
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
LFS = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"      # raw downloads (gitignored)
REPLAY_DIR = Path(__file__).resolve().parent / "replays"         # built replays (committed)
PHYS_CSV = "aus1league_physicalaggregates_20242025.csv"

HSR_MS = 5.5        # 19.8 km/h
SPRINT_MS = 7.0     # 25.2 km/h
DECEL_MS2 = -3.0
MAX_MS = 10.5       # anything faster is tracking noise
REPLAY_EVERY = 5    # keep every 5th 10fps frame -> 2 fps for the pitch view

POS_GROUP = {"Central Defender": "DF", "Full Back": "DF", "Midfield": "MF",
             "Wide Attacker": "FW", "Center Forward": "FW"}
AGG_POS_GROUP = {"Central Defender": "DF", "Full Back": "DF", "Midfield": "MF",
                 "Wide Attacker": "FW", "Center Forward": "FW", "Goalkeeper": "GK"}


def _fetch(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def download(match_id: int) -> Path:
    d = DATA_DIR / "raw" / str(match_id)
    m = f"matches/{match_id}/{match_id}"
    _fetch(f"{RAW}/{m}_match.json", d / "match.json")
    _fetch(f"{RAW}/{m}_dynamic_events.csv", d / "dynamic_events.csv")
    _fetch(f"{RAW}/{m}_phases_of_play.csv", d / "phases_of_play.csv")
    _fetch(f"{LFS}/{m}_tracking_extrapolated.jsonl", d / "tracking.jsonl")
    _fetch(f"{RAW}/aggregates/{PHYS_CSV}", DATA_DIR / "raw" / PHYS_CSV)
    return d


def _clock(ts: str) -> float:
    """'01:24:41.30' or '91:27.4' -> seconds."""
    parts = [float(p) for p in ts.split(":")]
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


def _f(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def baselines(match: dict, phys_path: Path) -> dict:
    """Season per-minute physical baselines for each player in the match."""
    rows = {r["player_id"]: r for r in csv.DictReader(open(phys_path))}
    by_group = defaultdict(list)
    for r in rows.values():
        by_group[AGG_POS_GROUP.get(r["position_group"], "MF")].append(r)

    def per_min(r):
        mins = max(1.0, _f(r["minutes_full_all"]))
        return {
            "m_per_min": _f(r["total_metersperminute_full_all"]),
            "hsr_per_min": _f(r["hsr_distance_full_all"]) / mins,
            "sprints_per_min": _f(r["sprint_count_full_all"]) / mins,
            "decels_per_min": _f(r["highdecel_count_full_all"]) / mins,
            "psv99": _f(r["psv99"]),
            "matches": int(_f(r["count_match"])),
        }

    group_avg = {}
    for g, rs in by_group.items():
        vals = [per_min(r) for r in rs]
        group_avg[g] = {k: sum(v[k] for v in vals) / len(vals) for k in vals[0]}
        group_avg[g]["matches"] = 0

    out = {}
    for p in match["players"]:
        r = rows.get(str(p["id"]))
        if r:
            out[p["id"]] = dict(per_min(r), source="season", agg_group=r["position_group"])
        else:
            g = _pos(p)
            out[p["id"]] = dict(group_avg.get(g, group_avg["MF"]), source=f"{g} league average",
                                agg_group=None)
    return out


def _pos(p: dict, agg_group: str | None = None) -> str:
    role = p["player_role"]
    if role["acronym"] == "GK":
        return "GK"
    if role["position_group"] in POS_GROUP:
        return POS_GROUP[role["position_group"]]
    return AGG_POS_GROUP.get(agg_group or "", "MF")


def build(match_id: int) -> Path:
    d = download(match_id)
    match = json.load(open(d / "match.json"))
    home_id, away_id = match["home_team"]["id"], match["away_team"]["id"]
    base = baselines(match, DATA_DIR / "raw" / PHYS_CSV)

    players = []
    idx = {}
    for p in match["players"]:
        side = "home" if p["team_id"] == home_id else "away"
        b = base[p["id"]]
        idx[p["id"]] = len(players)
        players.append({
            "id": p["id"], "i": len(players), "side": side, "num": p["number"],
            "name": p["short_name"], "pos": _pos(p, b.get("agg_group")),
            "role": p["player_role"]["acronym"],
            "start": _clock(p["start_time"]) if p["start_time"] else None,
            "end": _clock(p["end_time"]) if p["end_time"] else None,
            "baseline": {k: v for k, v in b.items() if k != "agg_group"},
        })

    # --- tracking: per-minute physical load + a 2 fps replay -----------------
    n = len(players)
    minute_stats: dict[int, dict[int, list]] = defaultdict(dict)  # minute -> i -> [dist, hsr, spr_d, sprints, decels, top]
    raw_hist: dict[int, list] = {}    # i -> last 5 raw (x, y)
    hist: dict[int, list] = {}        # i -> last 11 smoothed (x, y)
    last_v: dict[int, float] = {}
    spd_hist: dict[int, list] = {}    # i -> last 6 speeds
    sprint_run = [0] * n
    in_sprint = [False] * n
    in_decel = [False] * n
    frames = []
    first_t = None
    with open(d / "tracking.jsonl") as f:
        for line in f:
            fr = json.loads(line)
            if fr["period"] is None or fr["timestamp"] is None or not fr["player_data"]:
                continue
            t = _clock(fr["timestamp"])
            first_t = t if first_t is None else first_t
            minute = int(t // 60)
            ms = minute_stats[minute]
            for pd in fr["player_data"]:
                i = idx.get(pd["player_id"])
                if i is None or pd["x"] is None:
                    continue
                # Smooth positions (0.5 s moving average) before differentiating:
                # raw broadcast tracking jitters, which inflates sprints and decels.
                raw = raw_hist.setdefault(i, [])
                raw.append((pd["x"], pd["y"]))
                if len(raw) > 5:
                    raw.pop(0)
                sx = sum(p[0] for p in raw) / len(raw)
                sy = sum(p[1] for p in raw) / len(raw)
                h = hist.setdefault(i, [])
                h.append((sx, sy))
                if len(h) > 11:
                    h.pop(0)
                if len(h) < 11:
                    continue
                v = min(MAX_MS, math.dist(h[-1], h[0]))  # metres over the last 1.0 s
                prev = last_v.get(i, v)
                v = max(prev - 0.6, min(prev + 0.6, v))  # cap at 6 m/s^2 change
                last_v[i] = v
                sh = spd_hist.setdefault(i, [])
                sh.append(v)
                if len(sh) > 6:
                    sh.pop(0)
                st = ms.setdefault(i, [0.0, 0.0, 0.0, 0, 0, 0.0])
                st[0] += v * 0.1
                if HSR_MS <= v < SPRINT_MS:  # SkillCorner's HSR band excludes sprinting
                    st[1] += v * 0.1
                if v >= SPRINT_MS:
                    st[2] += v * 0.1
                    sprint_run[i] += 1
                    if sprint_run[i] >= 10 and not in_sprint[i]:
                        in_sprint[i] = True
                        st[3] += 1
                else:
                    sprint_run[i] = 0
                    if v < SPRINT_MS - 0.5:
                        in_sprint[i] = False
                if len(sh) == 6:
                    acc = (sh[-1] - sh[0]) / 0.5
                    if acc <= DECEL_MS2 and not in_decel[i]:
                        in_decel[i] = True
                        st[4] += 1
                    elif acc > -1.0:
                        in_decel[i] = False
                st[5] = max(st[5], v)
            if fr["frame"] % REPLAY_EVERY == 0:
                b = fr["ball_data"]
                g = (fr["possession"] or {}).get("group")
                frames.append([
                    round(t, 1), fr["period"],
                    None if b["x"] is None else round(b["x"], 1),
                    None if b["y"] is None else round(b["y"], 1),
                    1 if g == "home team" else 2 if g == "away team" else 0,
                    [[idx[pd["player_id"]], round(pd["x"], 1), round(pd["y"], 1)]
                     for pd in fr["player_data"]
                     if pd["player_id"] in idx and pd["x"] is not None],
                ])

    last_minute = max(minute_stats)
    per_minute = {str(i): [] for i in range(n)}
    for m in range(last_minute + 1):
        ms = minute_stats.get(m, {})
        for i in range(n):
            st = ms.get(i)
            per_minute[str(i)].append(None if st is None else
                                      [round(st[0], 1), round(st[1], 1), round(st[2], 1),
                                       st[3], st[4], round(st[5], 2)])

    # Broadcast tracking processed here reads systematically differently from
    # SkillCorner's own physical pipeline (different smoothing). Calibrate one factor
    # per metric: the median ratio of this match's full-match rate to season rate,
    # over outfield players with 45+ minutes. Fatigue then compares a player's recent
    # rate with (season rate x factor), so the bias cancels out.
    def _ratio(i, k, bk):
        rows = [x for x in per_minute[str(i)] if x]
        b = players[i]["baseline"][bk]
        if len(rows) < 45 or not b:
            return None
        return (sum(x[k] for x in rows) / len(rows)) / b

    calibration = {}
    for name, k, bk in (("m_per_min", 0, "m_per_min"), ("hsr_per_min", 1, "hsr_per_min"),
                        ("sprints_per_min", 3, "sprints_per_min")):
        rs = sorted(r for i, p in enumerate(players) if p["pos"] != "GK"
                    and (r := _ratio(i, k, bk)) is not None)
        calibration[name] = round(rs[len(rs) // 2], 3) if rs else 1.0

    # --- dynamic events: shots, goals, EPV momentum, pressure ----------------
    events = []
    epv = defaultdict(lambda: [0.0, 0.0])
    pressure = defaultdict(lambda: [[], []])  # pressure the *defending* team applied
    for r in csv.DictReader(open(d / "dynamic_events.csv")):
        side = 0 if int(r["team_id"]) == home_id else 1
        t = _clock(r["time_start"])
        m = int(t // 60)
        if r["event_type"] == "player_possession":
            epv[m][side] += _f(r["possession_epv_total"])
            if r["overall_pressure_start_id"]:
                pressure[m][1 - side].append(_f(r["overall_pressure_start_id"]))
            if r["end_type"] == "shot":
                events.append({
                    "t": round(t, 1), "type": "goal" if r["lead_to_goal"] == "True" else "shot",
                    "team": "home" if side == 0 else "away",
                    "player": int(r["player_id"]) if r["player_id"] else None,
                    "player_name": r["player_name"],
                    "xshot": round(_f(r["xshot_player_possession_max"]), 3),
                })
    momentum = []
    for m in range(last_minute + 1):
        pr = pressure.get(m, [[], []])
        momentum.append([round(epv[m][0], 4), round(epv[m][1], 4),
                         round(sum(pr[0]) / len(pr[0]), 2) if pr[0] else None,
                         round(sum(pr[1]) / len(pr[1]), 2) if pr[1] else None])

    # --- phases of play: how each team defends, per minute -------------------
    blocks = defaultdict(lambda: {"home": defaultdict(float), "away": defaultdict(float)})
    for r in csv.DictReader(open(d / "phases_of_play.csv")):
        t0, t1 = _clock(r["time_start"]), _clock(r["time_end"])
        defending = "away" if int(r["team_in_possession_id"]) == home_id else "home"
        kind = r["team_out_of_possession_phase_type"]
        t = t0
        while t < t1:
            m = int(t // 60)
            seg = min(t1, (m + 1) * 60) - t
            blocks[m][defending][kind] += seg
            t += seg
    block_minutes = [{s: dict(blocks[m][s]) for s in ("home", "away")} if m in blocks else None
                     for m in range(last_minute + 1)]

    out = {
        "match_id": match_id,
        "home": {"name": match["home_team"]["short_name"],
                 "color": match["home_team_kit"]["jersey_color"],
                 "number_color": match["home_team_kit"]["number_color"],
                 "score": match["home_team_score"]},
        "away": {"name": match["away_team"]["short_name"],
                 "color": match["away_team_kit"]["jersey_color"],
                 "number_color": match["away_team_kit"]["number_color"],
                 "score": match["away_team_score"]},
        "date": match["date_time"],
        "pitch": [match["pitch_length"], match["pitch_width"]],
        "home_side": match["home_team_side"],
        "periods": [{"period": p["period"], "start_frame": p["start_frame"]}
                    for p in match["match_periods"]],
        "start_t": first_t, "end_t": frames[-1][0],
        "players": players,
        "calibration": calibration,
        "per_minute": per_minute,       # i -> [[dist, hsr, sprint_dist, sprints, decels, top_speed] | None]
        "events": sorted(events, key=lambda e: e["t"]),
        "momentum": momentum,           # minute -> [home_epv, away_epv, home_press, away_press]
        "blocks": block_minutes,        # minute -> {side: {block_type: seconds}}
        "frames": frames,               # [t, period, ball_x, ball_y, poss, [[i, x, y], ...]]
        "credit": "SkillCorner Open Data (https://github.com/SkillCorner/opendata), MIT licence",
    }
    REPLAY_DIR.mkdir(exist_ok=True)
    path = REPLAY_DIR / f"{match_id}.replay.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")
    return path


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 1996435)
