# Undervisited Radar

Ranks under-visited Roblox games (under 25,000 visits) most likely to break out to 100,000 visits within 30 days.

Run: `python3 main.py [input.in] [output.out]` — with no args it reads the single `*.in` file in `/input` and writes `/output/<id>.out`.

Tuning: logistic model fitted on the 12 public practice snapshots (2,325 games, 68 breakouts); leave-one-case-out: 9/12 pass at score >= 0.4. A week-type drift gate caps picks at 0/3/5/10.
