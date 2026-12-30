# Sensitivity analysis of the archived browser benchmark

From the repository root run with Python 3.11, standard library only.

    python -m unittest discover -s research
    python research/shift.py

Source is docs/BENCH_RESULTS.md at d3764d6. The analysis reads category
counts and matched discordances from the single-run pooled report. It
checks pairwise feasibility and approximate agreement with printed exact
p values. It cannot validate individual trajectories or independence.
No browser, user data, accounts or language model are accessed.

Gain is the left minus right adverse-event rate, so positive favors right.
Uniform gives each category 1/7 weight. Drop bounds omit one category
and renormalize. Omit_min gives one minimizing category (ties possible).
TV radius is the smallest mass moved from high to low gain categories
to eliminate positive gain, keeping within-category rates fixed.
Zero means no initial advantage. An empty value denotes impossibility.
These are descriptive stress tests, not confidence intervals.
