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
        p = elo_prob(ta["rating"], tb["rating"])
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
            probs.append((0.65, elo_prob(ra["rating"], rb["rating"])))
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
    p_elo = elo_prob(ta["rating"], tb["rating"])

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
                              "prob": elo_prob(ta["rating"], tb["rating"])})
            out.append(entry)
    return jsonify(out)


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
