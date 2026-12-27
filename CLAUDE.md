# Project: changepoint_arena

> Read this file before writing code, notebooks, or prose in this repo. It is the
> contract. The PRD in `.llm/PRD_changepoint_arena.md` is the long form; this is the
> operational summary. If the two disagree, fix one of them, do not guess.

## Identity

Changepoint detection taught as an ARENA over PLANTED structural breaks. We generate a
time series with breaks we place ourselves (a mean shift, a variance shift, a trend
change), then measure every detector against those known break locations. Deliverables:
6 notebooks, 1 Streamlit app, a `src/` library, all CPU-only on a 2-CPU / 8 GB Codespace.

Sibling of `anomaly_detection_arena` (that project finds transient OUTLIERS; this one
finds persistent REGIME SHIFTS). Related to the model-monitoring / drift work (drift is a
changepoint in the input distribution) and to `prediction_intervals_arena` and
`fiscal_calendar_arena` (shared uv / Makefile / ruff / ty / pytest tooling).

Narrative arc (also the notebook order):
change is not an outlier -> why the moving average is late -> CUSUM (running evidence) ->
Bayesian online detection -> PELT offline + THE ARENA (showpiece) -> what to actually do.

## Thesis (the one claim everything serves)

Monitoring with a MOVING AVERAGE (or a raw threshold) notices a real regime shift about a
window LATE by construction, or it cries wolf on noise. CUSUM, BOCPD, and PELT flag the
break close to when it happened with far fewer false alarms. Judge detectors by DETECTION
DELAY versus FALSE-ALARM RATE (the tradeoff curve), never by a single hit-or-miss number.
"Your model never noticed the day the world changed" because a moving average is built to
notice late, and the statistics for noticing on time have existed since the 1950s.

## PROJECT_RULES (non-negotiable; the convention checker enforces the mechanical ones)

1. DELAY-AND-FALSE-ALARM-MEASURED. The arena must report BOTH detection delay and
   false-alarm rate against the planted breaks. A "did it detect the change" pass/fail,
   with no delay and no false-alarm numbers, is REJECTED. This is the project's reason to
   exist; protect it.
2. FROM-SCRATCH. `cusum`, `bocpd`, and `pelt` are implemented from scratch in `src/`.
   `ruptures` is a REFERENCE for validating PELT, not the implementation. Do not route a
   detector through a library and call it from scratch.
3. PLANTED-AND-ASSERTED. Because we place the breaks, timeliness and false alarms are
   checked against known ground truth in tests, not eyeballed. The moving-average lag,
   the CUSUM delay, the PELT recovery, and the delay-vs-false-alarm win are all asserted.
4. CHANGEPOINT != ANOMALY. A changepoint is a persistent shift to a new level; an anomaly
   is a transient outlier that returns to baseline. Different methods, different
   evaluation. Keep the distinction sharp in code, tests, and prose.
5. NO EM DASHES anywhere in the repo (code, comments, markdown, notebooks). Use commas,
   parentheses, or a spaced hyphen. The checker fails on the em-dash character.
6. UV ONLY. Every Python command runs through `uv` (`uv run`, `uv add`, `uv sync`). Never
   suggest or use `pip`, `conda`, `poetry`, `venv`, or a bare `python`.
7. NOTEBOOKS 01-06. Exactly the six notebooks below, numbered `01_`..`06_`, each under
   4 minutes on 2 CPUs. No stray or unnumbered notebooks.

## Stack and environment

Python 3.11+. Package manager: `uv`. CPU only, no GPU, 2 CPU / 8 GB.
Runtime deps: `numpy`, `scipy`, `pandas`, `ruptures`, `matplotlib`, `plotly`, `streamlit`,
`pydantic`, `pydantic-settings`, `pyyaml`.
Optional extra `drift`: `scikit-learn` (the drift-as-changepoint notebook only).
Dev extra: `pytest`, `ruff`, `ty`, `vulture`, `jupyter`, `ipykernel`, `nbconvert`, `nbclient`.
Data is synthetic-primary (planted breaks). One optional notebook may use a public,
KEYLESS series with documented regime changes. No scraping, no registration, no API keys.

## Repository layout

```
config/settings.yaml              break locations, shift sizes (mean/var/trend), noise, seeds
src/
  config.py                       pydantic-settings loader for config/settings.yaml
  data/generate.py                series with PLANTED changepoints + a no-change control
  detectors/
    moving_average.py             the late baseline: smoothed line + raw threshold
    cusum.py                      sequential cumulative-sum detector (FROM SCRATCH)
    bocpd.py                      Bayesian online detection, run-length distribution (FROM SCRATCH)
    pelt.py                       offline optimal partitioning + binary segmentation (FROM SCRATCH)
  evaluation/
    delay_falsealarm.py           detection delay + false-alarm rate vs planted breaks
    roc_of_monitoring.py          delay-vs-false-alarm tradeoff curves (ARL view)
    comparison.py                 the arena harness; `python -m src.evaluation.comparison`
  visualisation.py                shared plotting helpers
app/streamlit_app.py              break lab, MA lag, detector race, tradeoff dial
tools/
  check_conventions.py            house + project convention checks (see Guardrails)
  vulture_whitelist.py            hand-checked dead-code allowlist
notebooks/01_..06_.ipynb          see Notebooks
tests/                            behaviour tests vs planted breaks (see Testing)
outputs/figures/                  generated figures for the article
```

The import package is `src` (so `from src.detectors.cusum import ...` and
`python -m src.evaluation.comparison`). The project is a uv virtual project, not an
installed library; run everything from the repo root.

## Domain glossary (say it the same way everywhere)

- Changepoint: a persistent shift to a new regime (level, spread, or trend) that stays.
- Anomaly: a transient outlier that returns to baseline. An outlier detector flags the
  first point of a shift and then goes quiet, missing that the level moved for good.
- Mean / variance / trend shift: the three planted break types.
- Detection delay: number of periods from the true break to the alarm. Lower is better.
- False-alarm rate: alarms raised when nothing changed. Lower is better.
- ARL (average run length): expected time between false alarms; the axis behind the
  delay-vs-false-alarm tradeoff curve.
- Run-length distribution: BOCPD's belief over how long ago the last change was; read off
  P(a change just happened).
- Penalty: PELT's cost per added changepoint; trades fit against the number of breaks.
- Online vs offline: online monitors as data arrives (moving average, CUSUM, BOCPD);
  offline analyzes the whole history at once (PELT).
- Drift: a changepoint in the INPUT distribution, i.e. model monitoring framed this way.

## What each detector must do

- moving_average: smoothed line with a threshold, plus a raw-metric threshold. Built to be
  late: a step change surfaces about a window-length late, and the lag grows with the
  window. Treated fairly (both variants measured), not strawmanned.
- cusum: accumulate the running evidence that the mean has departed from its expected
  level; alarm when the accumulation crosses a bound. One idea: evidence adds up, noise
  cancels. The single bound trades delay against false alarms.
- bocpd: maintain a run-length distribution online; report the probability of a recent
  change. Output is a belief, contrasted with CUSUM's hard alarm.
- pelt: find the set of changepoints that best explains the whole series under a penalty,
  via optimal partitioning; binary segmentation is the simpler cousin. VALIDATE recovered
  locations against `ruptures`.

## Data generator

`src/data/generate.py` places breaks where configured, of each type (mean, variance,
trend), with tunable shift size, noise, and segment length, plus a clean no-change
control. Everything is seeded and reproducible. Because locations and types are known,
every evaluation is against ground truth.

## Evaluation and the arena

`src/evaluation/` computes detection delay and false-alarm rate against the planted breaks
(`delay_falsealarm.py`), builds the delay-vs-false-alarm tradeoff curves
(`roc_of_monitoring.py`), and runs the head-to-head over the moving average, CUSUM, BOCPD,
and PELT (`comparison.py`, the arena). The arena output always carries both numbers per
detector. `make arena` runs it.

## Configuration

`config/settings.yaml` holds break locations, shift sizes (mean/var/trend), noise levels,
segment lengths, and seeds. `src/config.py` loads it with `pydantic` / `pydantic-settings`
into a typed settings object. Code reads config, never hard-coded magic numbers for the
planted series.

## Commands (Makefile)

```
make setup        first-time: install uv if missing, uv sync --all-extras, register kernel
make sync         uv sync --all-extras
make lint         format + check + typecheck (ruff format, ruff check --fix, ty check src/)
make format       ruff format
make check        ruff check --fix
make typecheck    ty check src/
make deadcode     vulture inventory (REVIEW only, never auto-delete; whitelist hand-checked)
make conventions  python tools/check_conventions.py
make guardrails   deadcode + conventions
make test         pytest
make test-cov     pytest with coverage
make arena        run all detectors + the delay-vs-false-alarm comparison
make notebooks    execute all notebooks (timeout 240s each)
make run          streamlit app on :8501
make lab          jupyterlab on :8888
make clean        remove caches
make reset        clean + remove .venv
make ci           sync + lint + guardrails + test
make dev          lint + test (fast loop)
```

## Guardrails (mechanical, not prose)

- `make lint`: ruff (format, lint with E,F,W,I,UP,N,B,A,SIM,PTH; line length 99, E501
  ignored) and ty on `src/`.
- `make deadcode`: vulture at min-confidence 60 as an INVENTORY. Do not auto-delete;
  additions to `tools/vulture_whitelist.py` are hand-checked.
- `make conventions`: `tools/check_conventions.py` enforces, at minimum, no em dashes,
  uv-only (no pip/conda), notebooks numbered 01-06, and DELAY-AND-FALSE-ALARM-MEASURED
  (the arena reports both delay and false-alarm rate). Target: zero findings.
- `make guardrails` = deadcode + conventions. `make ci` = sync + lint + guardrails + test.

## Testing and acceptance

Tests assert REQUIRED BEHAVIOUR against the planted breaks, not that a function was called
a certain way. Do not mock the math. Required, asserted facts:

- `test_generate`: breaks land where configured; mean / variance / trend types are correct.
- `test_moving_average_lag`: the moving average detects a step change about a window-length
  late, and the lag grows with the window.
- `test_cusum`: CUSUM flags a planted mean shift within a small delay.
- `test_pelt`: PELT recovers the planted break locations offline and matches `ruptures`.
- `test_delay_falsealarm`: the changepoint methods beat the moving average on delay AND on
  false-alarm rate.

WITHHOLD rule: a detector reported only as "found the change", with no delay and no
false-alarm numbers, FAILS review. A claim without the tradeoff is not acceptable.

Also demonstrated (not necessarily a hard assert): an outlier detector flags a spike but
misses a persistent shift; BOCPD's change probability tracks the planted breaks; the
per-detector tradeoff curve; the optional real-data demo on a keyless public series.

## Notebooks (01-06, each under 4 minutes on 2 CPUs)

1. `01_change_is_not_an_outlier` - spike vs persistent shift; an outlier detector fails on
   the changepoint. Define changepoint vs anomaly.
2. `02_why_the_moving_average_is_late` - plant a step change; measure the lag and how it
   grows with the window. The showpiece setup.
3. `03_cusum_the_running_evidence` - build CUSUM from scratch; alarm within a few points;
   tune the bound to trade delay against false alarms.
4. `04_bayesian_online_detection` - build BOCPD from scratch; show the run-length
   distribution and P(recent change); contrast with CUSUM's hard alarm.
5. `05_pelt_offline_and_the_arena` - build PELT from scratch; recover all breaks; validate
   vs `ruptures`; then THE ARENA: score MA, CUSUM, BOCPD, PELT on delay and false alarms
   with the tradeoff curve. The showpiece.
6. `06_what_to_actually_do` - online vs offline; match the method to the change type; set
   the threshold or penalty from the tradeoff the setting demands; never monitor a step
   change with a long moving average; treat drift as a changepoint in the input.

## Streamlit app (`app/streamlit_app.py`)

Four panels: (1) break lab (place a mean/variance/trend change, see the true break marked),
(2) moving-average lag (watch the smoothed line cross the threshold after the break),
(3) detector race (CUSUM, BOCPD, PELT timings on one series), (4) tradeoff dial (move the
threshold or penalty, watch delay and false-alarm rate trade off).

## Working agreements for the agent

- Code-first. Prefer working `src/` code and asserted tests over prose.
- Before declaring a task done, run `make guardrails` and `make test` (or `make ci`) and
  report the real result. If something fails or was skipped, say so.
- Keep every notebook under 4 minutes; seed all randomness; small series.
- Reproducibility: seeded series and breaks; illustrative results, with the MECHANISM
  (smoothing lags, evidence accumulates) as the lesson, not one magic number.
- Validate PELT against `ruptures`; sanity-check CUSUM and BOCPD on known planted answers.
- Never weaken a guardrail or an assertion to make a target pass. Fix the code.

## As-built notes (the code as it stands)

- `make ci` is green: ruff, ty, vulture (zero findings), tools/check_conventions.py (zero
  findings), pytest (all pass). All six notebooks execute in sequence under `make notebooks`,
  each well under four minutes.
- Import package is `src`; this is a uv virtual project (`[tool.uv] package = false`). pytest
  resolves `src` via `pythonpath = ["."]`.
- BOCPD alarm signal: a rising edge of P(run length <= short_window) past a threshold, after a
  short burn-in. P(run length = 0) is pinned at the hazard under a constant hazard, so it is
  the collapse onto short run lengths, not that single cell, that marks a break.
- CUSUM default bound h = 8 (low delay and low false alarms at the default operating point).
  PELT default penalty is auto: 2 * sigma^2 * log n, matched to `ruptures` in tests.
- Arena headline: at a matched false-alarm rate (~0.002), CUSUM delay ~1.7 vs moving-average
  delay ~10. The moving average is late by construction, not by a strawman.
- Notebooks save every figure to outputs/figures/*.png and every number to outputs/data/*.json,
  through src/visualisation (validated colourblind-safe palette, no em dashes, ASCII minus).
  Keep the total figures at most 19 (currently 18). `make notebooks` executes in place.
- `make arena` writes outputs/data/arena_summary.json plus 05_arena_tradeoff.png and
  05_arena_scores.png. Non-finite values (such as PELT's ARL0) are written as JSON null.
- Dev tooling: pytest-cov is in the dev extra; vulture's pydantic-settings framework hooks are
  listed in `[tool.vulture] ignore_names`.

## Related repositories (siblings in the arena family)

Linked from the README. anomaly_detection_arena (transient OUTLIERS, the explicit sibling),
outlier_arena (outlier methods on planted anomalies), model_drift_detector (drift is a
changepoint in the input distribution), fiscal_calendar_arena (seasonality vs a real regime
change), prediction_intervals_arena (honest uncertainty), timeseries_101, and
hypothesis_testing_arena (are two groups actually different).

## Token rules

Caveman mode: ON (see `.claude/skills/caveman.md` when present). Terse, code-first,
minimal prose. Run `/compact` at notebook boundaries to keep context lean.

## References (why each method is here)

- Page (1954), Continuous Inspection Schemes: CUSUM.
- Basseville & Nikiforov (1993), Detection of Abrupt Changes: the theory.
- Adams & MacKay (2007), Bayesian Online Changepoint Detection: BOCPD.
- Killick, Fearnhead & Eckley (2012): PELT, linear-cost optimal changepoints.
- Truong, Oudre & Vayatis (2020): the `ruptures` methods (offline review).
- Aminikhanghahi & Cook (2017): survey of time-series changepoint detection.
