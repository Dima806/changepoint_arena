# changepoint_arena

### Changepoint Detection 101: Your Model Never Noticed the Day the World Changed

A hands-on arena that plants known structural breaks in a time series (a mean shift when a
price changes, a variance jump when a pipeline breaks, a slope change when demand turns),
then proves, measured against those planted breaks, that the monitoring most teams rely on,
a moving average or a threshold, notices a real regime change weeks late or not at all,
while proper changepoint methods flag the break close to when it happened with far fewer
false alarms. Everything is built from scratch and benchmarked on two CPU cores with free,
open-source tools.

The honest way to compare detectors is the tradeoff between **detection delay** and
**false-alarm rate**, never a single accuracy number. That tradeoff is the whole project.

![A moving average notices the step weeks late](outputs/figures/02_ma_lag.png)

## The thesis

Build a series where you know the exact moment it changed, because you put the break there.
Monitor it the way most teams do, with a moving average, and the smoothed line does not move
on the day of the break: it drifts toward the new level over the length of the window, so a
step change a human eye catches instantly takes weeks to cross any line you drew. The other
reflex, a raw threshold, either misses the shift or fires on ordinary noise. Run CUSUM,
Bayesian online detection (BOCPD), or PELT and they flag the break within a few points, with
far fewer false alarms. Score them honestly, on delay and false alarms against the planted
breaks, and the moving average loses on the tradeoff.

A **changepoint** (a persistent shift to a new level) is not an **anomaly** (a transient
outlier that returns). Different problem, different method, different evaluation.

## The measured result

The arena averages over many seeded series. Delay is measured against a planted mean shift;
the false-alarm rate is measured on a no-change control, where every alarm is false.

| detector | mean delay (periods) | false-alarm rate | notes |
|---|---|---|---|
| moving average | ~23 | ~0.0002 | late by construction; rarely false-alarms |
| raw threshold | ~0.8 | ~0.0034 | instant, but cries wolf on noise |
| CUSUM | ~2.4 | ~0.0006 | fast and quiet |
| BOCPD | ~0.9 | ~0.0007 | fast and quiet, with a probability |
| PELT (offline) | ~0.1 | ~0.0 | recovers every break, matches `ruptures` |

At a **matched** false-alarm rate, CUSUM's delay is about **1.7 periods versus the moving
average's 10**. The moving average cannot buy a low delay and a low false-alarm rate at the
same time; the changepoint methods can.

![Arena: delay and false alarms by detector](outputs/figures/05_arena_scores.png)

![Delay vs false-alarm tradeoff](outputs/figures/05_arena_tradeoff.png)

## What is inside

- **A planted-changepoint generator** ([src/data/generate.py](src/data/generate.py)):
  mean, variance, and trend shifts at chosen locations, a no-change control, a multi-break
  series, and a spike-plus-shift series (anomaly next to a changepoint).
- **Four detectors, built from scratch** ([src/detectors/](src/detectors/)):
  - `moving_average` - the smoothed-line and raw-threshold baselines, built to be late.
  - `cusum` - the sequential cumulative-sum detector (evidence adds up, noise cancels).
  - `bocpd` - Bayesian online changepoint detection: the run-length posterior, a probability
    that a change just happened.
  - `pelt` - offline optimal partitioning with pruning, plus binary segmentation. Validated
    against the `ruptures` library.
- **An honest evaluation** ([src/evaluation/](src/evaluation/)): detection delay,
  false-alarm rate, the delay-vs-false-alarm tradeoff curve (the ARL view), and the arena
  harness that scores everyone.
- **Six notebooks**, a **Streamlit app**, and a `src/` library, all CPU-only.

## Notebooks

| # | Notebook | What it shows |
|---|---|---|
| 01 | [change is not an outlier](notebooks/01_change_is_not_an_outlier.ipynb) | A spike vs a persistent shift; an outlier detector fires at the shift onset then goes silent |
| 02 | [why the moving average is late](notebooks/02_why_the_moving_average_is_late.ipynb) | The built-in lag, measured, and how it grows with the window |
| 03 | [CUSUM, the running evidence](notebooks/03_cusum_the_running_evidence.ipynb) | CUSUM from scratch; flags the break in a few points; the bound trades delay vs false alarms |
| 04 | [Bayesian online detection](notebooks/04_bayesian_online_detection.ipynb) | BOCPD from scratch; the run-length posterior; detection as belief |
| 05 | [PELT offline and the arena](notebooks/05_pelt_offline_and_the_arena.ipynb) | PELT recovers every break (matches `ruptures`); the measured comparison |
| 06 | [what to actually do](notebooks/06_what_to_actually_do.ipynb) | Online vs offline; match the method to the change; drift as a changepoint |

![BOCPD run-length posterior](outputs/figures/04_runlength.png)

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). No GPU, runs in a 2-CPU / 8 GB Codespace.

```bash
make setup        # install deps into a venv and register the Jupyter kernel
make ci           # lint (ruff + ty), guardrails (vulture + conventions), tests
make arena        # run every detector and the delay-vs-false-alarm comparison
make notebooks    # execute all six notebooks
make run          # launch the Streamlit app
make help         # list every target
```

## The Streamlit app

Four panels: a **break lab** (place a mean, variance, or trend change), the **moving-average
lag** (watch the smoothed line cross the line late), a **detector race** (CUSUM, BOCPD, and
PELT on one series), and a **tradeoff dial** (move the knob, watch delay and false alarms
trade). Launch it with `make run`.

## Project layout

```
config/settings.yaml   break locations, shift sizes, noise, seeds (pydantic-settings)
src/data/              the planted-changepoint generator
src/detectors/         moving_average, cusum, bocpd, pelt (all from scratch)
src/evaluation/        delay_falsealarm, roc_of_monitoring, comparison (the arena)
src/visualisation.py   shared, colourblind-safe plotting
app/streamlit_app.py   the interactive version
notebooks/             01-06
tools/                 check_conventions.py, vulture_whitelist.py
tests/                 behaviour asserted against the planted breaks
outputs/figures/       saved PNGs    outputs/data/ saved JSON
```

## Reproducibility and guardrails

Series and breaks are seeded. The moving-average lag, the CUSUM delay, the PELT recovery (and
its match to `ruptures`), and the delay-vs-false-alarm win are all asserted against the
planted breaks in [tests/](tests/). `make guardrails` runs a dead-code inventory (vulture) and
a convention check (no em dashes, uv-only, notebooks 01-06, and the project rule that the
arena must report BOTH delay and false-alarm rate).

## Related projects

Part of a family of hands-on, plant-the-truth arenas by [Dima806](https://github.com/Dima806):

- [anomaly_detection_arena](https://github.com/Dima806/anomaly_detection_arena) - the sibling: transient OUTLIERS, where this one does persistent REGIME SHIFTS.
- [outlier_arena](https://github.com/Dima806/outlier_arena) - six outlier-detection methods on planted anomalies (the spike, not the shift).
- [model_drift_detector](https://github.com/Dima806/model_drift_detector) - drift detection for ML models; drift is a changepoint in the input distribution.
- [fiscal_calendar_arena](https://github.com/Dima806/fiscal_calendar_arena) - time-series structure done honestly; separating a real break from a seasonal turn.
- [prediction_intervals_arena](https://github.com/Dima806/prediction_intervals_arena) - honest uncertainty on a prediction; the same "report the number that matters" ethos.
- [timeseries_101](https://github.com/Dima806/timeseries_101) - the properties that make time-ordered data different.
- [hypothesis_testing_arena](https://github.com/Dima806/hypothesis_testing_arena) - are two groups actually different; the statistical cousin of "has the regime changed".

## References

- Page (1954), *Continuous Inspection Schemes* (CUSUM).
- Adams and MacKay (2007), *Bayesian Online Changepoint Detection*.
- Killick, Fearnhead and Eckley (2012), *Optimal Detection of Changepoints with a Linear Computational Cost* (PELT).
- Truong, Oudre and Vayatis (2020), *Selective Review of Offline Change Point Detection Methods* (the `ruptures` methods).

## License

Apache-2.0. See [LICENSE](LICENSE).
