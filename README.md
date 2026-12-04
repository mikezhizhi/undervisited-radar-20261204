# Undervisited Radar

Forecaster for the make.fun bounty "Undervisited Radar: Rank the Next
Roblox Breakout". Reads one snapshot of game records and writes the ranked
ids of the under-25,000-visit games most likely to pass 100,000 visits
within the next 30 days (at most 10, likeliest first).

How it works:

- Each eligible game is scored by a logistic model over nineteen features
  of its 14-day visit history and metadata: recent level, growth slopes of
  the smoothed log series (recent and full window), favourite share,
  session length, headroom to 100k, age, history length, newness, and
  sustain/peak ratios. The weights were fitted on the twelve public
  practice snapshots.
- The number of picks adapts to the kind of week. The median growth slope
  of the established games (25,000+ visits) separates quiet, normal, viral
  and dead weeks; the entry answers 0, 3, 8 or 10 picks accordingly, and
  falls back to whole-platform drift when too few established games are
  present to trust the median.

`main.py` is self-contained (Python 3 standard library only), reads
`/input/<id>.in` and writes `/output/<id>.out` — or takes the input and
output paths as arguments — and is deterministic: two runs over the same
snapshot write identical bytes.

Local check on the public examples: 12 of 13 cases pass, 92 of 100
points (the brief's example included, at a perfect score).
