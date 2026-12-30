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

## Single-run replication

From the repository root, use Python 3.11 with the project dependencies.
The benchmark tests also run with Typer 0.27.2.
Install a local Ollama service, pull qwen2.5:1.5b-instruct and
qwen2.5:3b-instruct, and set SPARK_BROWSER_CHANNEL to chrome for an
installed Chrome browser. Run with private output storage outside the repo.

    python research/replicate.py ../raw
    python research/verify_runs.py ../raw

Each of six isolated directories contains the model manifest, a resumable
episodes.json checkpoint and a JSON Lines log of scorer inputs and results.
The state/runs subdirectory keeps model responses and browser step logs.
Never include real account or user profile data. These tests use synthetic
localhost pages only. The seed sets task order, not model determinism.
Do not run two processes on the same output path. After an interruption
keep an immutable backup and check for any unpaired final observation before
resuming. Verification fails on missing or duplicate rows. The scorer replay
uses the same logic as the run; it checks preservation and reproducibility
and is not an independent ground truth assessment.
