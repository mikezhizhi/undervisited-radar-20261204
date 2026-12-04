import json, math, os, sys
from statistics import median

W = [2.2449, 1.0474, -1.0371, 0.4649, 0.5166, 0.33, -0.1216, 0.3616,
     -1.9411, 0.2283, 0.8651, 0.282, 0.6255, -0.6649, 0.0061, 0.2626,
     -0.4307, 0.9891, 0.3152]
B = -3.4548
MU = [4.6539, 0.0188, 0.0142, 0.053, 0.0525, 13.8987, 11.447, 3.5728,
      0.3733, 0.5114, 0.8523, 0.1273, 0.7391, 0.0904, 0.1415, 0.001,
      0.7705, 0.7386, 0.9787]
SD = [1.5583, 0.1177, 0.0441, 0.152, 0.0298, 7.7481, 0.0715, 1.5817,
      0.4837, 0.4999, 0.2877, 0.3333, 1.9702, 0.1333, 0.3672, 0.0069,
      0.2651, 0.2431, 2.3905]


def slope(y):
    n = len(y)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2
    my = sum(y) / n
    d = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (v - my) for i, v in enumerate(y)) / d if d else 0.0


def score_game(g):
    d = [float(v) for v in (g.get("daily_visits") or [])]
    nz = [v for v in d if v]
    n = len(nz)
    lvl = median(nz[-5:]) if nz else 0.0
    m3 = [median(d[j:j + 3]) for j in range(len(d) - 2)]
    lm = [math.log(v + 1) for v in m3]
    s7 = slope(lm[-7:])
    s14 = slope(lm)
    hist = 1 if n >= 8 else 0
    new = 1 if n <= 4 else 0
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0) / max(visits, 1)
    sess = float(g.get("avg_session_min") or 0)
    gap = 100000 - visits
    days = float(g.get("days_since_release") or 0)
    l = math.log(max(lvl, 1))
    sh = s7 * hist
    pk = max(m3) if m3 else 0
    sus = median(d[-3:]) / pk if d and pk else 0.0
    lpk = d[-1] / max(d[-7:]) if d and max(d[-7:]) else 0.0
    x = [l, sh, sh * sh, s14 * hist, fav, sess, math.log(max(gap, 1)),
         math.log(max(days, 1)), 1 if days > 60 else 0, 1 if days > 30 else 0,
         n / 14, new, l * new, lvl * 30 / max(gap, 1), s7 * (1 - hist), sh * fav,
         sus, lpk, l * s7]
    z = B + sum(w * (v - m) / s for w, v, m, s in zip(W, x, MU, SD))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def run(inp, outp):
    with open(inp) as f:
        snap = json.load(f)
    games = snap.get("games") or []
    agg = []
    for g in games:
        d = g.get("daily_visits") or []
        for j, v in enumerate(d):
            if j >= len(agg):
                agg.append(0)
            agg[j] += v
    if agg:
        first = sum(agg[:3]) / min(3, len(agg))
        last = sum(agg[-3:]) / min(3, len(agg))
        drift = last / max(first, 1)
    else:
        drift = 0.0
    cap = 0 if drift < 1.08 else 3 if drift < 1.3 else 5 if drift < 1.6 else 10
    ranked = []
    if cap:
        scored = []
        for g in games:
            if float(g.get("visits") or 0) < 25000:
                scored.append((score_game(g), str(g.get("id"))))
        scored.sort(key=lambda t: (-t[0], t[1]))
        ranked = [i for _, i in scored[:cap]]
    os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
    with open(outp, "w") as f:
        f.write(json.dumps({"ranked": ranked}))


def main():
    if len(sys.argv) > 1:
        inp, outp = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
        if outp is None:
            outp = "/output/" + os.path.splitext(os.path.basename(inp))[0] + ".out"
    else:
        names = sorted(fn for fn in os.listdir("/input") if fn.endswith(".in"))
        inp = "/input/" + names[0]
        outp = "/output/" + os.path.splitext(names[0])[0] + ".out"
    try:
        run(inp, outp)
    except Exception:
        try:
            os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
            with open(outp, "w") as f:
                f.write(json.dumps({"ranked": []}))
        except Exception:
            pass


if __name__ == "__main__":
    main()
