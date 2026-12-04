# Undervisited Radar

## Task

Given a snapshot of a game catalogue (`{"games": [...]}`), pick the
small games that deserve a closer look: titles with modest lifetime
visits whose recent daily traffic suggests they are quietly taking
off. The program writes `{"ranked": [...]}` with the chosen game ids,
best candidate first.

## Method

Each game below 25,000 visits is described by 19 features built from
its daily visit series and metadata: the current traffic level (log
scale), least-squares slopes of the log-smoothed series over the last
week and over the full history, favourite rate, average session
length, head-room to 100k visits, age, history length, and a few
interaction terms. A logistic model over the standardised features
produces a score; games are ranked by score with ties broken by id.

The number of picks adapts to the catalogue itself. If at least five
established games (25k+ visits) have a usable trend, the median of
their slopes selects the cap (0/3/8/10); otherwise a catalogue-wide
drift ratio between the latest and earliest days is used instead
(0/3/5/10).

## Running

    python3 main.py input.in output.out

With no arguments, the first `.in` file in `/input` is processed and
the result is written to the matching `.out` file in `/output`. Any
failure along the way degrades to an empty `{"ranked": []}` result
instead of a crash.

## Local practice score

92/100 (12 of 13 public practice cases passed).
