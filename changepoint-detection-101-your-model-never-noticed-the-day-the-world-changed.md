# Your Model Never Noticed the Day the World Changed

I placed a change in a time series at a moment I chose, then timed the detectors. A moving average was about 23 points late. CUSUM took 3, and stayed faster even at the same false-alarm rate.

You have watched this dashboard. A number runs flat for months, then steps to a new level and stays: a competitor launched, a price moved, a logging job started dropping events, a model you shipped went stale. The smoothed line you watch did not move that day. It crept there over weeks, and by the time it crossed any threshold the decisions were made. You heard about it from someone else.

That lateness is built in, and I can measure it.

I built an arena. I place the breaks myself (a step in the mean, a jump in the variance, a change in trend) alongside a clean control with no change. Knowing where they are, I score each method two ways: detection delay, the points from the true break to the first alarm, and the false-alarm rate, how often it fires on the control. Give me either number alone and I can make any detector look good.

## A changepoint is not an outlier

An anomaly is a single point that jumps away from the baseline and then returns. A changepoint (a break, or regime shift) is a move to a new level that stays. Fraud screens care about the spike; anyone running a system cares about the shift, which is when a model's assumptions stop holding.

![01_spike_vs_shift.png](outputs/figures/01_spike_vs_shift.png)

The dotted line near t=250 is an anomaly: it jumps once and falls back. The dashed line near t=550 is a changepoint: the level steps up and stays.

Now aim a plain outlier rule at that persistent shift: flag any point more than three standard deviations from the running mean (a "three-sigma" rule, the usual shorthand for "unusually far").

![01_outlier_detector.png](outputs/figures/01_outlier_detector.png)

It fires at the jumps, then goes silent: the running mean catches up and fresh points stop looking unusual. It flagged a few odd points, never that the level had moved for good.

**An outlier detector flags the first surprising point and then goes quiet. A changepoint detector has to keep telling you the level moved and stayed moved.**

## The moving average is late by design

A moving average replaces each point with the average of the last w points, the window. Plant a clean step and watch the smoothed line.

![02_ma_lag.png](outputs/figures/02_ma_lag.png)

The raw series steps up at the break. The moving average bends slowly and crosses its alarm band long after the step: with a 50-point window the delay is about 23 points. A point is often a day on a dashboard, so more than three weeks. That is the half-window lag: the average sits between old and new until the break has moved through.

If the lag is about half the window, a wider window should slow detection in proportion. It does.

![02_ma_lag_vs_window.png](outputs/figures/02_ma_lag_vs_window.png)

The delay rises in proportion to the window (step size fixed): about 4 to 5 points at a window of 10, 18 at 40, 67 at 150. Two extra points of window cost about one point of delay, the half-window lag again. Drop the smoothing and the raw series reacts at once but to every noisy point too, so it cries wolf; the arena below scores it noisiest.

**You cannot smooth your way to a timely alarm. More smoothing is just more delay: one knob, not two.**

## CUSUM: add up the evidence

The fix is seventy years old; E. S. Page published it in 1954. Instead of checking the latest point against a line, add up the evidence that the mean has moved. A real shift pushes the points the same way every time, so they pile up. Noise has no direction, so it cancels. CUSUM is short for cumulative sum.

The whole method is a few lines. Standardize each point (as standard deviations from the quiet baseline), subtract a slack value k (roughly half the smallest shift you want to catch), keep a running sum that never drops below zero, and alarm when it crosses a bound h.

```python
# CUSUM: evidence for a shift accumulates, noise cancels
s_hi = s_lo = 0.0
for z in standardized:               # z = (x - baseline_mean) / baseline_sd
    s_hi = max(0.0, s_hi + z - k)    # evidence the mean rose
    s_lo = max(0.0, s_lo - z - k)    # evidence the mean fell
    if s_hi > h or s_lo > h:         # alarm, then reset
        fire()
        s_hi = s_lo = 0.0
```

On that series CUSUM catches the step in about 3 points, against the moving average's 23.

**CUSUM adds up the evidence over many points, so it fires while the shift is still small, before the moving average has reacted at all.**

## BOCPD: a detector that reports a belief

CUSUM gives a hard yes or no; sometimes you want a probability. Bayesian Online Changepoint Detection (Adams and MacKay, 2007) works online, updating as each point arrives, and tracks the run length (the points since the last change) as a distribution. When recent points stop fitting the current run, it reckons the last change was recent, and that change of mind is the signal.

![04_runlength.png](outputs/figures/04_runlength.png)

The orange line is the most likely run length, how long ago the last change was: it climbs while a regime holds, then drops to zero at each planted break (here 200 and 400) as the belief resets. You are watching the detector change its mind as each point arrives. On a separate single-break run it fires in about 3, like CUSUM; across the arena it averages about 0.9.

## PELT: recover every break at once

The methods so far work online, point by point. With the whole history in hand you can read it all at once: the offline job. PELT (Pruned Exact Linear Time; Killick, Fearnhead and Eckley, 2012) finds the breaks that best explain the series under a penalty per break, so it does not shatter the series into noise.

![05_pelt_recovery.png](outputs/figures/05_pelt_recovery.png)

I planted three mean shifts at 300, 600 and 900, and PELT recovered exactly those three, agreeing point for point with the `ruptures` library, which keeps "I wrote it myself" honest. Online detectors say a change is happening now; PELT hands you the exact break dates for a postmortem.

## The arena: delay against false alarms

"Found the change" means nothing until you know how late it was and how often it cries wolf. The arena scores every method over 40 seeded mean-shift series (a step partway through 1,200 points) plus the no-change control.

![05_arena_scores.png](outputs/figures/05_arena_scores.png)

The left panel is mean detection delay, averaged over the 40 series: about 23 points for the moving average, 2.4 for CUSUM (the single run earlier was 3), 0.9 for BOCPD, near zero for PELT, which works offline. The right panel is the false-alarm rate on the quiet control. Here the raw threshold, with no smoothing, is the warning: it reacts at once but fires constantly on noise, the noisiest bar by far. They sit at different false-alarm rates, so the fair comparison comes next.

The skeptic says the moving average is just set too cautiously. So I sweep both across their thresholds and plot delay against false-alarm rate, where lower and to the left is better.

![05_arena_tradeoff.png](outputs/figures/05_arena_tradeoff.png)

CUSUM's curve sits below the moving average's across the whole range, not at one lucky point. Held to a matched false-alarm rate of about two in a thousand, one operating point, CUSUM's delay is about 1.7 against the moving average's 10, nearly six times faster.

**Score a monitor by where its curve sits in the delay against false-alarm plane, across the whole sweep. One catch on one series tells you almost nothing.**

## Match the method to the change

Not every break is a mean step; the type decides what to watch.

![06_method_by_change_type.png](outputs/figures/06_method_by_change_type.png)

A mean shift is the easy case. A variance shift, where the level holds but the spread widens, fools a mean-only rule: it trips on the larger swings after about 4 points, then keeps firing (about 40 false alarms) without ever signaling that the spread, not the level, moved. A spread-aware detector, here BOCPD, catches it cleanly in about 2. A trend change, where a flat series starts to slope, is the slowest: a mean CUSUM needs about 12 points and BOCPD can miss it, because a new slope and noise look alike at first. Watch the statistic that moves when the regime changes.

The same framing covers model monitoring: drift, when a model's inputs wander from the training data, is a changepoint in the input distribution.

![06_drift_as_changepoint.png](outputs/figures/06_drift_as_changepoint.png)

Here the planted shift is abrupt, so CUSUM on the feature stream flags it in about 4 points. Drift that creeps in gradually behaves like the trend case above, slower to catch.

**So you do not need a separate drift stack. Point the same detector at the model's inputs, and a stale model shows up as just another break.**

## What to take away

- A changepoint is a lasting shift, not a one-off spike; an outlier detector fires once, goes quiet, and misses it.
- A long moving average lags a step change by about half its window, by construction (a 50-point window on daily data is weeks late).
- Score a monitor on detection delay and false-alarm rate together, at a matched operating point; either number alone is gameable.
- Model drift is a changepoint in the inputs; point a detector there.

The statistics for noticing a regime change on time have existed since the 1950s. The reason your dashboard noticed late is that it was built to.

Code, notebooks and the arena that produced every figure:

https://github.com/Dima806/changepoint_arena

Related, if this was useful:

anomaly_detection_arena, the sibling project, on catching transient outliers rather than persistent shifts

https://github.com/Dima806/anomaly_detection_arena

model_drift_detector, drift framed as a changepoint in the input distribution

https://github.com/Dima806/model_drift_detector

prediction_intervals_arena, on reporting an honest range instead of one confident number

https://github.com/Dima806/prediction_intervals_arena

Tags: Data Science, Machine Learning, MLOps, Time Series, Changepoint Detection

## References

1. Page, E. S. (1954). Continuous Inspection Schemes. Biometrika 41, 100 to 115. The original CUSUM.
2. Adams, R. P. and MacKay, D. J. C. (2007). Bayesian Online Changepoint Detection. arXiv 0710.3742.
3. Killick, R., Fearnhead, P. and Eckley, I. A. (2012). Optimal Detection of Changepoints with a Linear Computational Cost. JASA 107, 1590 to 1598. PELT.
4. Truong, C., Oudre, L. and Vayatis, N. (2020). Selective Review of Offline Change Point Detection Methods. Signal Processing 167. The `ruptures` survey.
