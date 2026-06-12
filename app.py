"""Match Oracle - local web UI for the Dota 2 and CS2 predictors.

Loads the trained models from the sibling project folders:
  ../dota2-predictor/model   (draft logistic regression + team Elo)
  ../cs2-predictor/model     (team Elo + per-map stats)

Run:  python app.py   then open http://127.0.0.1:8013
"""
import itertools
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import requests
from flask import Flask, jsonify, request

ROOT = Path(__file__).parent


def _model_dir(sibling: str, bundled: str) -> Path:
    """Prefer the sibling predictor project (freshest after retraining);
    fall back to the models bundled into this repo (used in cloud deploys)."""
    dev = ROOT.parent / sibling / "model"
    return dev if dev.exists() else ROOT / "models" / bundled


DOTA_MODEL = _model_dir("dota2-predictor", "dota")
CS2_MODEL = _model_dir("cs2-predictor", "cs2")

UA = {"User-Agent": "Mozilla/5.0 (match-predictor web ui)"}
MAP_SMOOTHING = 4
MAP_BETA = 0.7

app = Flask(__name__, static_folder="static", static_url_path="")

dota_bundle = joblib.load(DOTA_MODEL / "draft_model.joblib")
dota_ratings = json.loads(
    (DOTA_MODEL / "team_ratings.json").read_text(encoding="utf-8"))
cs2_ratings = json.loads(
    (CS2_MODEL / "team_ratings.json").read_text(encoding="utf-8"))


def _load_meta(model_dir: Path) -> dict:
    f = model_dir / "meta.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


# form_beta is fitted by each trainer's backtest (0 = form doesn't help)
DOTA_BETA = float(_load_meta(DOTA_MODEL).get("form_beta", 0.0))
CS2_BETA = float(_load_meta(CS2_MODEL).get("form_beta", 0.0))
ROSTER_BETA = 0.8  # heuristic: 14-day roster winrate diff (Dota only)

HERO_BY_ID = {h["id"]: h["name"] for h in dota_bundle["heroes"]}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


HERO_BY_NORM = {norm(h["name"]): h["id"] for h in dota_bundle["heroes"]}


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def elo_prob(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


def team_prob(ta: dict, tb: dict, beta: float, extra_logit: float = 0.0) -> float:
    """Elo log-odds + fitted recent-form term (+ optional extra term)."""
    lo = math.log(10) * (ta["rating"] - tb["rating"]) / 400.0
    lo += beta * (ta.get("recent_winrate", 0.5) - tb.get("recent_winrate", 0.5))
    return sigmoid(lo + extra_logit)


class UserError(Exception):
    pass


@app.errorhandler(UserError)
def user_error(e):
    return jsonify({"error": str(e)}), 400


# ---------------------------------------------------------------- dota

def dota_resolve_hero(name: str) -> int:
    key = norm(name)
    if key in HERO_BY_NORM:
        return HERO_BY_NORM[key]
    partial = [n for n in HERO_BY_NORM if key and (key in n or n in key)]
    if len(partial) == 1:
        return HERO_BY_NORM[partial[0]]
    raise UserError(f"unknown or ambiguous hero: {name}")


def dota_resolve_team(query: str) -> dict:
    key = norm(query)
    exact = [t for t in dota_ratings.values() if norm(t["name"]) == key]
    if exact:
        return exact[0]
    partial = [t for t in dota_ratings.values() if key in norm(t["name"])]
    if not partial:
        raise UserError(f"no Dota team matching '{query}'")
    return max(partial, key=lambda t: t["games"])


def dota_draft_prob(radiant_ids: list[int], dire_ids: list[int]) -> float:
    id2idx = dota_bundle["id2idx"]
    n = len(id2idx)
    x = np.zeros((1, 2 * n), dtype=np.float32)
    for h in radiant_ids:
        x[0, id2idx[h]] = 1.0
    for h in dire_ids:
        x[0, n + id2idx[h]] = 1.0
    return float(dota_bundle["model"].predict_proba(x)[0, 1])


@app.get("/api/dota/heroes")
def dota_heroes():
    return jsonify(sorted(HERO_BY_ID.values()))


@app.get("/api/dota/teams")
def dota_teams():
    teams = [t for t in dota_ratings.values() if t["games"] >= 8]
    teams.sort(key=lambda t: -t["rating"])
    return jsonify([{"name": t["name"], "rating": t["rating"],
                     "games": t["games"]} for t in teams])


@app.post("/api/dota/predict")
def dota_predict():
    body = request.get_json(force=True)
    r_heroes = [h for h in (body.get("radiant_heroes") or []) if h.strip()]
    d_heroes = [h for h in (body.get("dire_heroes") or []) if h.strip()]
    r_team = (body.get("radiant_team") or "").strip()
    d_team = (body.get("dire_team") or "").strip()
    weight = float(body.get("team_weight", 0.65))

    parts, out = [], {}

    if r_heroes or d_heroes:
        if len(r_heroes) != 5 or len(d_heroes) != 5:
            raise UserError("drafts need exactly 5 heroes per side")
        r_ids = [dota_resolve_hero(h) for h in r_heroes]
        d_ids = [dota_resolve_hero(h) for h in d_heroes]
        p = dota_draft_prob(r_ids, d_ids)
        parts.append({"label": "Draft model", "prob": p})
        out["radiant_draft"] = [HERO_BY_ID[i] for i in r_ids]
        out["dire_draft"] = [HERO_BY_ID[i] for i in d_ids]

    if r_team and d_team:
        ta, tb = dota_resolve_team(r_team), dota_resolve_team(d_team)
        p = team_prob(ta, tb, DOTA_BETA)
        parts.append({"label": "Team Elo", "prob": p})
        out["radiant_team"] = ta
        out["dire_team"] = tb

    if not parts:
        raise UserError("provide two teams, two full drafts, or both")

    if len(parts) == 2:
        blended = weight * parts[1]["prob"] + (1 - weight) * parts[0]["prob"]
        label = f"Blended ({weight:.0%} team / {1 - weight:.0%} draft)"
    else:
        blended, label = parts[0]["prob"], parts[0]["label"]

    out.update({"parts": parts, "prob": blended, "label": label,
                "sides": ["Radiant", "Dire"]})
    return jsonify(out)


@app.get("/api/dota/live")
def dota_live():
    games = requests.get("https://api.opendota.com/api/live",
                         headers=UA, timeout=20).json()
    out = []
    for g in games:
        if not (g.get("team_name_radiant") or g.get("team_name_dire")):
            continue
        entry = {
            "radiant": g.get("team_name_radiant") or "Radiant",
            "dire": g.get("team_name_dire") or "Dire",
        }
        probs = []
        ra = dota_ratings.get(str(g.get("team_id_radiant")))
        rb = dota_ratings.get(str(g.get("team_id_dire")))
        if ra and rb:
            probs.append((0.65, team_prob(ra, rb, DOTA_BETA)))
        players = g.get("players") or []
        r_picks = [p["hero_id"] for p in players
                   if p.get("team") == 0 and p.get("hero_id")]
        d_picks = [p["hero_id"] for p in players
                   if p.get("team") == 1 and p.get("hero_id")]
        id2idx = dota_bundle["id2idx"]
        if (len(r_picks) == 5 and len(d_picks) == 5
                and all(h in id2idx for h in r_picks + d_picks)):
            probs.append((0.35, dota_draft_prob(r_picks, d_picks)))
            entry["radiant_draft"] = [HERO_BY_ID[h] for h in r_picks]
            entry["dire_draft"] = [HERO_BY_ID[h] for h in d_picks]
        if probs:
            total_w = sum(w for w, _ in probs)
            entry["prob"] = sum(w * p for w, p in probs) / total_w
        out.append(entry)
    return jsonify(out)


# ---------------------------------------------------------------- cs2

def cs2_resolve_team(query: str) -> dict:
    key = norm(query)
    exact, partial = [], []
    for t in cs2_ratings.values():
        keys = {norm(t["name"]), norm(t.get("acronym")), norm(t.get("slug"))}
        if key in keys:
            exact.append(t)
        elif any(key in k for k in keys if k):
            partial.append(t)
    pool = exact or partial
    if not pool:
        raise UserError(f"no CS2 team matching '{query}'")
    return max(pool, key=lambda t: t["games"])


def cs2_overall_wr(t: dict) -> float:
    wins = sum(w for w, _ in t["maps"].values())
    games = sum(g for _, g in t["maps"].values())
    return (wins + 5 * 0.5) / (games + 5)


def cs2_map_dev(t: dict, mp: str):
    overall = cs2_overall_wr(t)
    wins, games = t["maps"].get(mp, [0, 0])
    smoothed = (wins + MAP_SMOOTHING * overall) / (games + MAP_SMOOTHING)
    return logit(smoothed) - logit(overall), smoothed, games


def cs2_series_prob(map_probs: list[float]) -> float:
    need = len(map_probs) // 2 + 1
    total = 0.0
    for outcome in itertools.product([1, 0], repeat=len(map_probs)):
        if sum(outcome) < need:
            continue
        p = 1.0
        for won, pm in zip(outcome, map_probs):
            p *= pm if won else (1 - pm)
        total += p
    return total


@app.get("/api/cs2/teams")
def cs2_teams():
    teams = [t for t in cs2_ratings.values() if t["games"] >= 6]
    teams.sort(key=lambda t: -t["rating"])
    return jsonify([{"name": t["name"], "rating": t["rating"],
                     "games": t["games"]} for t in teams])


@app.get("/api/cs2/maps")
def cs2_maps():
    counts: dict[str, int] = {}
    for t in cs2_ratings.values():
        for mp, (_, g) in t["maps"].items():
            counts[mp] = counts.get(mp, 0) + g
    top = [m for m in sorted(counts, key=lambda m: -counts[m])
           if not m.lower().startswith("cs_")][:10]
    return jsonify(top)


@app.post("/api/cs2/predict")
def cs2_predict():
    body = request.get_json(force=True)
    a = (body.get("team_a") or "").strip()
    b = (body.get("team_b") or "").strip()
    if not a or not b:
        raise UserError("provide both team names")
    maps = [m for m in (body.get("maps") or []) if m.strip()]
    bo = int(body.get("bo") or (len(maps) if len(maps) % 2 == 1 else 3))

    ta, tb = cs2_resolve_team(a), cs2_resolve_team(b)
    p_elo = team_prob(ta, tb, CS2_BETA)

    out = {"team_a": {k: ta[k] for k in ("name", "rating", "games",
                                         "recent_winrate")},
           "team_b": {k: tb[k] for k in ("name", "rating", "games",
                                         "recent_winrate")},
           "elo_prob": p_elo, "bo": bo}

    if maps:
        map_rows, probs = [], []
        for mp in maps[:bo]:
            dev_a, wr_a, n_a = cs2_map_dev(ta, mp)
            dev_b, wr_b, n_b = cs2_map_dev(tb, mp)
            p = sigmoid(logit(p_elo) + MAP_BETA * (dev_a - dev_b))
            probs.append(p)
            map_rows.append({"map": mp, "prob": p,
                             "a_wr": wr_a, "a_n": n_a,
                             "b_wr": wr_b, "b_n": n_b})
        while len(probs) < bo:
            probs.append(p_elo)
        out["maps"] = map_rows
        out["prob"] = cs2_series_prob(probs)
        out["label"] = f"Elo + map stats, BO{bo}"
    else:
        out["prob"] = p_elo
        out["label"] = "Elo only"
    return jsonify(out)


@app.get("/api/cs2/upcoming")
def cs2_upcoming():
    out = []
    for status in ("current", "upcoming"):
        batch = requests.get(
            "https://api.bo3.gg/api/v1/matches",
            params={"page[limit]": 40, "sort": "start_date",
                    "filter[matches.status][eq]": status,
                    "filter[matches.discipline_id][eq]": 1},
            headers=UA, timeout=20).json()
        for m in batch.get("results", []):
            ta = cs2_ratings.get(str(m.get("team1_id")))
            tb = cs2_ratings.get(str(m.get("team2_id")))
            entry = {
                "live": status == "current",
                "start": (m.get("start_date") or "")[:16].replace("T", " "),
                "tier": (m.get("tier") or "?").upper(),
                "bo": m.get("bo_type"),
                "slug": m.get("slug"),
            }
            if ta and tb:
                entry.update({"team_a": ta["name"], "team_b": tb["name"],
                              "prob": team_prob(ta, tb, CS2_BETA)})
            out.append(entry)
    return jsonify(out)


# ------------------------------------------------- player roster form (dota)
# Background worker: for Dota teams shown on the Today page, look up the
# current 5-man roster (OpenDota /proPlayers) and each player's win/loss over
# the last 14 days. Cached; refreshed gradually to respect rate limits.

_od_lock = threading.Lock()
_od_last = 0.0


def od_get(path: str, params: dict | None = None):
    global _od_last
    with _od_lock:
        wait = 1.1 - (time.time() - _od_last)
        if wait > 0:
            time.sleep(wait)
        _od_last = time.time()
    r = requests.get(f"https://api.opendota.com/api{path}",
                     params=params, headers=UA, timeout=20)
    r.raise_for_status()
    return r.json()


_roster_want: set[int] = set()
_roster_cache: dict[int, dict] = {}
_pro_players = {"data": [], "ts": 0.0}


def _roster_worker():
    while True:
        try:
            stale = [t for t in list(_roster_want)
                     if t not in _roster_cache
                     or time.time() - _roster_cache[t]["ts"] > 6 * 3600]
            if stale:
                if (not _pro_players["data"]
                        or time.time() - _pro_players["ts"] > 86400):
                    _pro_players["data"] = od_get("/proPlayers")
                    _pro_players["ts"] = time.time()
                for tid in stale[:8]:
                    roster = [p for p in _pro_players["data"]
                              if p.get("team_id") == tid
                              and p.get("is_current_team_member")][:5]
                    wins = games = 0
                    for p in roster:
                        try:
                            wl = od_get(f"/players/{p['account_id']}/wl",
                                        {"date": 14})
                            wins += wl.get("win", 0)
                            games += wl.get("win", 0) + wl.get("lose", 0)
                        except Exception:
                            pass
                    _roster_cache[tid] = {
                        # need a real sample before trusting the signal
                        "form": (wins / games) if games >= 20 else None,
                        "games": games, "players": len(roster),
                        "ts": time.time(),
                    }
        except Exception:
            pass
        time.sleep(20)


threading.Thread(target=_roster_worker, daemon=True).start()


# ---------------------------------------------------------------- today page

_today_cache = {"ts": 0.0, "data": None}
GAME_DISCIPLINES = (("cs2", 1), ("dota", 4))


def _bo3_list(disc: int, status: str) -> list:
    r = requests.get(
        "https://api.bo3.gg/api/v1/matches",
        params={"page[limit]": 50, "sort": "start_date",
                "filter[matches.status][eq]": status,
                "filter[matches.discipline_id][eq]": disc},
        headers=UA, timeout=20)
    r.raise_for_status()
    return r.json().get("results", [])


def _slug_names(slug: str):
    """'team-spirit-vs-navi-junior-12-06-2026' -> ('team-spirit', 'navi-junior')"""
    if not slug or "-vs-" not in slug:
        return None
    left, right = slug.split("-vs-", 1)
    right = "-".join(right.split("-")[:-3]) or right
    return left, right


_dota_name_index: dict | None = None


def _match_dota_team(slug_part: str):
    global _dota_name_index
    if _dota_name_index is None:
        _dota_name_index = {norm(t["name"]): (int(tid), t)
                            for tid, t in dota_ratings.items()}
    key = norm(slug_part)
    if len(key) < 3:
        return None
    if key in _dota_name_index:
        return _dota_name_index[key]
    hits = [v for k, v in _dota_name_index.items()
            if (key in k or k in key) and abs(len(k) - len(key)) <= 6]
    if not hits:
        return None
    return max(hits, key=lambda v: v[1]["games"])


def _build_today() -> dict:
    rows, seen = [], set()
    for game, disc in GAME_DISCIPLINES:
        for status in ("current", "upcoming"):
            try:
                batch = _bo3_list(disc, status)
            except Exception:
                batch = []
            for m in batch:
                slug = m.get("slug")
                if not slug or slug in seen:
                    continue
                seen.add(slug)
                entry = {"game": game, "live": status == "current",
                         "start": (m.get("start_date") or "")[:16],
                         "tier": (m.get("tier") or "?").upper(),
                         "bo": m.get("bo_type")}
                if game == "cs2":
                    ta = cs2_ratings.get(str(m.get("team1_id")))
                    tb = cs2_ratings.get(str(m.get("team2_id")))
                    if ta and tb:
                        entry.update(
                            team_a=ta["name"], team_b=tb["name"],
                            prob=team_prob(ta, tb, CS2_BETA),
                            form_a=ta["recent_winrate"],
                            form_b=tb["recent_winrate"])
                else:
                    names = _slug_names(slug)
                    if names:
                        hit_a = _match_dota_team(names[0])
                        hit_b = _match_dota_team(names[1])
                        if hit_a and hit_b and hit_a[0] != hit_b[0]:
                            (ida, ta), (idb, tb) = hit_a, hit_b
                            _roster_want.update((ida, idb))
                            ca = _roster_cache.get(ida)
                            cb = _roster_cache.get(idb)
                            extra, rf_a, rf_b = 0.0, None, None
                            if (ca and cb and ca["form"] is not None
                                    and cb["form"] is not None):
                                rf_a, rf_b = ca["form"], cb["form"]
                                extra = ROSTER_BETA * (rf_a - rf_b)
                            entry.update(
                                team_a=ta["name"], team_b=tb["name"],
                                prob=team_prob(ta, tb, DOTA_BETA, extra),
                                form_a=ta["recent_winrate"],
                                form_b=tb["recent_winrate"],
                                roster_a=rf_a, roster_b=rf_b)
                if "prob" in entry:
                    rows.append(entry)
    rows.sort(key=lambda r: (not r["live"], r["start"]))
    return {"updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            "matches": rows[:80]}


@app.get("/api/today")
def today():
    if not _today_cache["data"] or time.time() - _today_cache["ts"] > 600:
        _today_cache["data"] = _build_today()
        _today_cache["ts"] = time.time()
    return jsonify(_today_cache["data"])


@app.get("/")
def index():
    return app.send_static_file("index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8013))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    try:
        from waitress import serve
        print(f"Serving on http://{host}:{port} (waitress)")
        serve(app, host=host, port=port, threads=8)
    except ImportError:
        app.run(host=host, port=port)
