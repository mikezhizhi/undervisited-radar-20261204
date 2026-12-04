# Undervisited Radar

## Task
Given a snapshot of games — total visits, favourites, average session
length, age, and a daily visit series — rank the small games most
likely to be overlooked gems: quiet momentum, still under 25,000 visits.

## Method
Each candidate becomes nineteen features: recent activity level, short
and full-history growth slopes of a median-smoothed log series,
favourite rate, session length, headroom, age flags, and interactions
between them. A fixed logistic model scores them; ordering is by
score, ties broken by id. The list length is set by a regime check:
the median growth slope of established games decides the cap, with a
platform-wide drift ratio (latest vs earliest days) as fallback, so
the cap lands on 0, 3, 5, 8, or 10 picks depending on the week type.

## Running
    python3 main.py <input.in> <output.out>
With no arguments it takes the first `.in` file in `/input` and writes
the matching `.out` in `/output`, as JSON: `{"ranked": ["<id>", ...]}`.

## Local practice score
Public practice set: 92/100 (12 of 13 cases passed).
