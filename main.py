"""Undervisited radar: rank small games that look ready to break out.

Reads one snapshot, scores every game below a visit ceiling with a
fixed logistic model over nineteen features, and writes the top ids.
The shortlist size comes from a regime check on established games,
falling back to a platform-wide drift measure.
"""
import json
import math
import os
import statistics
import sys

# Model parameters: one (weight, centre, scale) row per feature, in the
# order features are assembled; contribution is weight*(value-centre)/scale.
PARAM_TABLE = [
    (1.8387, 4.6539, 1.5583),    # f0  log level of recent daily visits
    (1.2153, 0.0188, 0.1177),    # f1  short slope, established games only
    (-0.8129, 0.0142, 0.0441),   # f2  square of f1
    (0.2659, 0.053, 0.152),      # f3  full-history slope, established only
    (0.2815, 0.0525, 0.0298),    # f4  favourites per visit
    (0.3006, 13.8987, 7.7481),   # f5  average session length, minutes
    (-0.1194, 11.447, 0.0715),   # f6  log headroom below 100k visits
    (0.1197, 3.5728, 1.5817),    # f7  log days since release
    (-0.9801, 0.3733, 0.4837),   # f8  released more than 60 days ago
    (0.0818, 0.5114, 0.4999),    # f9  released more than 30 days ago
    (0.4795, 0.8523, 0.2877),    # f10 active days, normalised
    (0.2478, 0.1273, 0.3333),    # f11 brand-new flag
    (0.2312, 0.7391, 1.9702),    # f12 log level interacted with newness
    (-0.3118, 0.0904, 0.1333),   # f13 level scaled by remaining headroom
    (-0.0159, 0.1415, 0.3672),   # f14 short slope, unestablished games
    (0.3264, 0.001, 0.0069),     # f15 established slope times favourite rate
    (-0.3556, 0.7705, 0.2651),   # f16 recent level versus historical peak
    (1.1555, 0.7386, 0.2431),    # f17 last day versus best of the last week
    (0.1833, 0.9787, 2.3905),    # f18 log level times short slope
]

BIAS, VISIT_CEILING, HEADROOM_BASE = -6.1103, 25000, 100000

# --- sequence helpers ------------------------------------------------------
def least_squares_slope(values):
    # Slope of the best-fit line through the values against their index.
    count = len(values)
    if count < 2:
        return 0.0
    centre_x = (count - 1) / 2
    centre_y = sum(values) / count
    denom = numer = 0.0
    for idx, val in enumerate(values):
        offset = idx - centre_x
        denom += offset * offset
        numer += offset * (val - centre_y)
    return numer / denom if denom else 0.0

def rolling_median(series, width=3):
    """Median of every contiguous window of ``width`` items, in order."""
    return [statistics.median(series[start:start + width])
            for start in range(len(series) - width + 1)]

def log_smoothed(series):
    """Rolling-median smooth a daily series, then map v -> log(v + 1)."""
    return [math.log(v + 1) for v in rolling_median(series)]

# --- per-game quantities ---------------------------------------------------
def daily_series(game):
    # The game's daily visit counts as a fresh list of floats.
    raw = game.get("daily_visits") or []
    return [float(x) for x in raw]

def game_basics(game):
    # First-pass quantities that several features are built from.
    daily = daily_series(game)
    active = [v for v in daily if v != 0]
    active_count = len(active)
    recent_level = statistics.median(active[-5:]) if active else 0.0
    smoothed = rolling_median(daily)
    logged = [math.log(v + 1) for v in smoothed]

    visits_total = float(game.get("visits", 0))
    return {
        "daily": daily, "active_count": active_count, "level": recent_level,
        "smoothed": smoothed, "slope_week": least_squares_slope(logged[-7:]),
        "slope_all": least_squares_slope(logged),
        "established": 1 if active_count >= 8 else 0,
        "brand_new": 1 if active_count <= 4 else 0, "visits": visits_total,
        "fav_rate": float(game.get("favorites", 0)) / max(visits_total, 1),
        "session": float(game.get("avg_session_min", 0)),
        "gap": HEADROOM_BASE - visits_total,
        "age_days": float(game.get("days_since_release", 0)),
    }

def build_features(basics):
    """Assemble the nineteen model features, in PARAM_TABLE order."""
    log_level = math.log(max(basics["level"], 1))
    gated_slope = basics["slope_week"] * basics["established"]

    smoothed = basics["smoothed"]
    peak = max(smoothed) if smoothed else 0
    daily = basics["daily"]
    sustain = statistics.median(daily[-3:]) / peak if daily and peak else 0.0
    if daily:
        week_peak = max(daily[-7:])
        last_share = daily[-1] / week_peak if week_peak else 0.0
    else:
        last_share = 0.0
    age, gap = basics["age_days"], basics["gap"]
    hist, new, fav = basics["established"], basics["brand_new"], basics["fav_rate"]

    # One entry per row of PARAM_TABLE, in the same order.
    return [
        log_level, gated_slope, gated_slope * gated_slope,
        basics["slope_all"] * hist, fav, basics["session"],
        math.log(max(gap, 1)), math.log(max(age, 1)),
        1 if age > 60 else 0, 1 if age > 30 else 0,
        basics["active_count"] / 14, new, log_level * new,
        basics["level"] * 30 / max(gap, 1),
        basics["slope_week"] * (1 - hist), gated_slope * fav,
        sustain, last_share, log_level * basics["slope_week"],
    ]

def score_features(features):
    """Apply the logistic model to one feature vector."""
    logit = BIAS
    for value, params in zip(features, PARAM_TABLE):
        weight, centre, scale = params
        logit += weight * (value - centre) / scale
    return 1 / (1 + math.exp(-max(-30, min(30, logit))))

def score_game(game):
    return score_features(build_features(game_basics(game)))

# --- shortlist size --------------------------------------------------------
def platform_drift(games):
    """Ratio of recent to early platform-wide daily visits."""
    totals = []
    for game in games:
        for idx, val in enumerate(daily_series(game)):
            while len(totals) <= idx:
                totals.append(0.0)
            totals[idx] += val
    if not totals:
        return 0.0
    edge = min(3, len(totals))
    early, late = sum(totals[:3]) / edge, sum(totals[-3:]) / edge
    return late / max(early, 1)

def established_slopes(games):
    # Full-history log slopes of games already above the ceiling.
    return [least_squares_slope(log_smoothed(daily_series(game)))
            for game in games
            if float(game.get("visits", 0)) >= VISIT_CEILING
            and len(daily_series(game)) >= 3]

def choose_cap(games):
    """Decide how many picks this snapshot should produce."""
    slopes = established_slopes(games)
    if len(slopes) >= 5:
        middle = statistics.median(slopes)
        if middle < -0.018:
            return 0
        if middle < -0.002:
            return 3
        if middle < 0.015:
            return 8
        return 10
    drift = platform_drift(games)
    if drift < 1.08:
        return 0
    if drift < 1.3:
        return 3
    if drift < 1.6:
        return 5
    return 10

def rank_games(games):
    cap = choose_cap(games)
    if cap <= 0:
        return []
    scored = [(score_game(game), str(game.get("id"))) for game in games
              if float(game.get("visits", 0)) < VISIT_CEILING]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for _, game_id in scored[:cap]]

# --- input / output plumbing -----------------------------------------------
def resolve_paths(argv):
    if len(argv) > 1:
        source = argv[1]
        if len(argv) > 2:
            return source, argv[2]
        stem = os.path.splitext(os.path.basename(source))[0]
        return source, os.path.join("/output", stem + ".out")
    candidates = sorted(name for name in os.listdir("/input")
                        if name.endswith(".in"))
    source = os.path.join("/input", candidates[0])
    stem = os.path.splitext(candidates[0])[0]
    return source, os.path.join("/output", stem + ".out")

def write_result(target, ranked):
    folder = os.path.dirname(target)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(target, "w") as handle:
        json.dump({"ranked": ranked}, handle)

def run(argv):
    target = None
    try:
        source, target = resolve_paths(argv)
        with open(source) as handle:
            snapshot = json.load(handle)
        write_result(target, rank_games(snapshot.get("games", [])))
    except Exception:
        if target is not None:
            try:
                write_result(target, [])
            except Exception:
                pass

if __name__ == "__main__":
    run(sys.argv)
