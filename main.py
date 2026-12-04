#!/usr/bin/env python3
"""Undervisited radar: surface small games that look ready to break out.

The program reads one snapshot JSON of the form {"games": [...]} and
writes {"ranked": [...]} holding the ids of the most promising games
that are still below the established-visit ceiling.  How many ids are
returned is not fixed: a separate cap step looks at how the whole
catalogue is trending and decides how many picks the week deserves.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------

BIAS = -6.1103

# One row per feature: (label, weight, centre, spread).
# Scoring standardises each feature as (x - centre) / spread, scales it
# by weight and accumulates the terms in exactly the order listed here.
PARAM_TABLE = [
    ("log_level",         1.8387,  4.6539, 1.5583),
    ("hist_slope7",       1.2153,  0.0188, 0.1177),
    ("hist_slope7_sq",   -0.8129,  0.0142, 0.0441),
    ("hist_slope_all",    0.2659,  0.0530, 0.1520),
    ("fav_rate",          0.2815,  0.0525, 0.0298),
    ("session_min",       0.3006, 13.8987, 7.7481),
    ("log_gap",          -0.1194, 11.4470, 0.0715),
    ("log_days",          0.1197,  3.5728, 1.5817),
    ("older_60d",        -0.9801,  0.3733, 0.4837),
    ("older_30d",         0.0818,  0.5114, 0.4999),
    ("history_share",     0.4795,  0.8523, 0.2877),
    ("is_new",            0.2478,  0.1273, 0.3333),
    ("level_x_new",       0.2312,  0.7391, 1.9702),
    ("level_per_gap",    -0.3118,  0.0904, 0.1333),
    ("fresh_slope7",     -0.0159,  0.1415, 0.3672),
    ("hist_slope_x_fav",  0.3264,  0.0010, 0.0069),
    ("sustain",          -0.3556,  0.7705, 0.2651),
    ("last_peak_ratio",   1.1555,  0.7386, 0.2431),
    ("level_x_slope7",    0.1833,  0.9787, 2.3905),
]

VISIT_CEILING = 25000     # at/above this many visits a game is established
GAP_REFERENCE = 100000    # head-room for growth is measured against this

# ---------------------------------------------------------------------------
# Small series helpers
# ---------------------------------------------------------------------------


def middle_value(values):
    """Median of a non-empty sequence of numbers."""
    ordered = sorted(values)
    count = len(ordered)
    half = count // 2
    if count % 2:
        return ordered[half]
    return (ordered[half - 1] + ordered[half]) / 2


def least_squares_slope(series):
    """Slope of the least-squares line through (0, y0), (1, y1), ..."""
    n = len(series)
    if n < 2:
        return 0.0
    mid_x = (n - 1) / 2
    mean_y = sum(series) / n
    numer = 0.0
    denom = 0.0
    for idx, val in enumerate(series):
        dx = idx - mid_x
        numer += dx * (val - mean_y)
        denom += dx * dx
    if denom == 0:
        return 0.0
    return numer / denom


def smooth_by_three(series):
    """Rolling median over each window of three consecutive points."""
    out = []
    for j in range(len(series) - 2):
        out.append(middle_value(series[j:j + 3]))
    return out


def log_shifted(series):
    """Element-wise log(v + 1), the scale on which trends are fitted."""
    return [math.log(v + 1) for v in series]


def daily_of(game):
    """The game's daily visit counts as a list of floats."""
    return [float(v) for v in (game.get("daily_visits") or [])]


def ratio_or_zero(numer, denom):
    """numer / denom, or 0.0 when the denominator is zero."""
    return numer / denom if denom != 0 else 0.0

# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------


def prepare_curves(game):
    """Return (daily, nonzero, smoothed, log_curve) for one game."""
    daily = daily_of(game)
    nonzero = [v for v in daily if v != 0]
    smoothed = smooth_by_three(daily)
    return daily, nonzero, smoothed, log_shifted(smoothed)


def build_features(game):
    """Assemble the 19 model features for a single game, in table order."""
    daily, nonzero, smoothed, log_curve = prepare_curves(game)
    n_hist = len(nonzero)

    level = middle_value(nonzero[-5:]) if nonzero else 0.0
    slope7 = least_squares_slope(log_curve[-7:])
    slope_all = least_squares_slope(log_curve)

    has_history = 1 if n_hist >= 8 else 0
    is_new = 1 if n_hist <= 4 else 0

    visits = float(game.get("visits", 0))
    fav_rate = float(game.get("favorites", 0)) / max(visits, 1)
    session = float(game.get("avg_session_min", 0))
    gap = GAP_REFERENCE - visits
    days = float(game.get("days_since_release", 0))

    log_level = math.log(max(level, 1))
    gated_slope = slope7 * has_history
    peak = max(smoothed) if smoothed else 0

    if daily:
        sustain = ratio_or_zero(middle_value(daily[-3:]), peak)
        last_peak = ratio_or_zero(daily[-1], max(daily[-7:]))
    else:
        sustain = 0.0
        last_peak = 0.0

    return [
        log_level,
        gated_slope,
        gated_slope * gated_slope,
        slope_all * has_history,
        fav_rate,
        session,
        math.log(max(gap, 1)),
        math.log(max(days, 1)),
        1 if days > 60 else 0,
        1 if days > 30 else 0,
        n_hist / 14,
        is_new,
        log_level * is_new,
        level * 30 / max(gap, 1),
        slope7 * (1 - has_history),
        gated_slope * fav_rate,
        sustain,
        last_peak,
        log_level * slope7,
    ]


def score_features(feats):
    """Logistic score of a 19-feature vector, accumulated term by term."""
    z = BIAS
    for value, (_label, weight, centre, spread) in zip(feats, PARAM_TABLE):
        z += weight * (value - centre) / spread
    # Keep the logistic input in a numerically tame range.
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))

# ---------------------------------------------------------------------------
# How many picks this snapshot earns
# ---------------------------------------------------------------------------


def catalogue_drift(games):
    """Recent-vs-early ratio of the day-by-day summed catalogue traffic."""
    totals = []
    for game in games:
        for idx, val in enumerate(game.get("daily_visits") or []):
            while len(totals) <= idx:
                totals.append(0.0)
            totals[idx] += float(val)
    if not totals:
        return 0.0
    head = sum(totals[:3]) / min(3, len(totals))
    tail = sum(totals[-3:]) / min(3, len(totals))
    return tail / max(head, 1)


def established_slopes(games):
    """Log-curve slopes of established games long enough to have a trend."""
    slopes = []
    for game in games:
        if float(game.get("visits", 0)) < VISIT_CEILING:
            continue
        daily = daily_of(game)
        if len(daily) < 3:
            continue
        slopes.append(least_squares_slope(log_shifted(smooth_by_three(daily))))
    return slopes


def pick_cap(games):
    """Decide the number of ranked picks for this snapshot: 0/3/5/8/10."""
    slopes = established_slopes(games)
    if len(slopes) >= 5:
        med = middle_value(slopes)
        if med < -0.018:
            return 0
        if med < -0.002:
            return 3
        if med < 0.015:
            return 8
        return 10
    drift = catalogue_drift(games)
    if drift < 1.08:
        return 0
    if drift < 1.3:
        return 3
    if drift < 1.6:
        return 5
    return 10

# ---------------------------------------------------------------------------
# Ranking and I/O
# ---------------------------------------------------------------------------


def rank_games(games):
    """Ids of the top-scoring under-ceiling games, best first."""
    cap = pick_cap(games)
    if cap <= 0:
        return []
    scored = []
    for game in games:
        if float(game.get("visits", 0)) >= VISIT_CEILING:
            continue
        scored.append((score_features(build_features(game)), str(game.get("id"))))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _score, gid in scored[:cap]]


def resolve_paths(argv):
    """Work out (input_path, output_path) from the command line."""
    if len(argv) > 1:
        in_path = argv[1]
        if len(argv) > 2:
            return in_path, argv[2]
        stem = os.path.splitext(os.path.basename(in_path))[0]
        return in_path, os.path.join("/output", stem + ".out")
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    stem = os.path.splitext(names[0])[0]
    return os.path.join("/input", names[0]), os.path.join("/output", stem + ".out")


def write_result(out_path, payload):
    folder = os.path.dirname(out_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def main(argv):
    out_path = None
    try:
        in_path, out_path = resolve_paths(argv)
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        write_result(out_path, {"ranked": rank_games(snapshot.get("games", []))})
    except Exception:
        if out_path is not None:
            try:
                write_result(out_path, {"ranked": []})
            except Exception:
                pass


if __name__ == "__main__":
    main(sys.argv)
