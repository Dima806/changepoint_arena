"""changepoint_arena, the interactive version.

Four panels, matching the notebooks:

1. Break lab:        place a mean / variance / trend change (or a spike next to a shift)
                     and see the series with the true break marked.
2. Moving-average lag: watch the smoothed line cross its threshold well after the break.
3. Detector race:    run CUSUM, BOCPD, and PELT on one series and see each alarm's timing.
4. Tradeoff dial:    move the threshold or penalty and watch delay and false alarms trade.

Run with ``make run`` (``streamlit run app/streamlit_app.py``).
"""

from __future__ import annotations

import streamlit as st

from src.config import load_config
from src.data import generate
from src.detectors.bocpd import bocpd, bocpd_detect
from src.detectors.cusum import cusum_detect
from src.detectors.moving_average import ma_detect, raw_threshold_detect
from src.detectors.pelt import binary_segmentation, pelt
from src.evaluation.delay_falsealarm import detection_delay, false_alarm_rate
from src.visualisation import plot_detector, plot_runlength, plot_series


def _fmt(alarm: int | None, location: int) -> str:
    """Format a first-alarm index as a detection delay."""
    return f"{alarm - location} periods" if alarm is not None else "missed"


cfg = load_config()
st.set_page_config(page_title="changepoint_arena", layout="wide")
st.title("changepoint_arena")
st.caption(
    "Plant a known break, then measure how late each monitor notices it. "
    "A changepoint is a persistent shift, not a transient outlier."
)

panel = st.sidebar.radio(
    "Panel",
    ["Break lab", "Moving-average lag", "Detector race", "Tradeoff dial"],
)
st.sidebar.markdown("---")
n = st.sidebar.slider("series length", 400, 2000, cfg.n, step=100)
noise = st.sidebar.slider("noise sd", 0.2, 3.0, cfg.noise_sd, step=0.1)
seed = st.sidebar.number_input("seed", 0, 9999, cfg.seed)


if panel == "Break lab":
    kind = st.selectbox("break kind", ["mean", "variance", "trend", "spike + shift", "multi"])
    location = st.slider("break location", 50, n - 50, min(cfg.mean_shift.location, n - 50))
    if kind == "mean":
        delta = st.slider("level jump (delta)", -6.0, 6.0, cfg.mean_shift.delta, step=0.5)
        series = generate.mean_shift(n, location, delta, noise, seed=seed)
    elif kind == "variance":
        factor = st.slider("variance factor", 1.0, 6.0, cfg.variance_shift.factor, step=0.5)
        series = generate.variance_shift(n, location, factor, noise, seed=seed)
    elif kind == "trend":
        slope = st.slider("slope after break", -0.2, 0.2, cfg.trend_change.slope, step=0.01)
        series = generate.trend_change(n, location, slope, noise, seed=seed)
    elif kind == "spike + shift":
        series = generate.spike_and_shift(
            n,
            cfg.spike.spike_location,
            cfg.spike.spike_size,
            location,
            cfg.spike.shift_delta,
            noise,
            seed=seed,
        )
        st.info("The dotted line is a transient anomaly; the dashed line is the changepoint.")
    else:
        series = generate.multi_mean_shifts(
            n, cfg.multi.locations, cfg.multi.deltas, noise, seed=seed
        )
    st.caption(
        f"planted break locations {series.changepoints or 'none'} "
        f"of kind(s) {series.kinds or 'none'}"
    )
    st.pyplot(
        plot_series(
            series.y, series.changepoints, series.anomalies, title=f"{kind}: planted break"
        )
    )

elif panel == "Moving-average lag":
    location = st.slider("break location", 50, n - 50, min(cfg.mean_shift.location, n - 50))
    delta = st.slider("level jump (delta)", 0.5, 6.0, cfg.mean_shift.delta, step=0.5)
    window = st.slider("moving-average window", 5, 200, cfg.detectors.ma_window, step=5)
    k = st.slider("threshold k (in sd)", 0.5, 3.0, cfg.detectors.ma_k, step=0.25)
    series = generate.mean_shift(n, location, delta, noise, seed=seed)
    ma_result = ma_detect(series.y, window, k, cfg.baseline_n)
    raw_result = raw_threshold_detect(series.y, cfg.detectors.raw_k, cfg.baseline_n)
    first = ma_result.first_alarm_from(location)
    if first is not None:
        st.metric("moving-average detection delay", f"{first - location} periods")
    else:
        st.metric("moving-average detection delay", "never crossed")
    st.pyplot(
        plot_detector(
            series.y,
            ma_result,
            series.changepoints,
            threshold=None,
            stat_label="smoothed line",
            title=f"Moving average, window {window}",
        )
    )
    st.caption(
        f"The raw-threshold monitor fires {len(raw_result.alarms)} times on the same "
        "series: instant, but it also cries wolf on noise."
    )

elif panel == "Detector race":
    location = st.slider("break location", 50, n - 50, min(cfg.mean_shift.location, n - 50))
    delta = st.slider("level jump (delta)", 0.5, 6.0, cfg.mean_shift.delta, step=0.5)
    series = generate.mean_shift(n, location, delta, noise, seed=seed)
    cusum_result = cusum_detect(
        series.y, cfg.detectors.cusum_k, cfg.detectors.cusum_h, cfg.baseline_n
    )
    bocpd_result = bocpd_detect(
        series.y, cfg.detectors.bocpd_lambda, cfg.detectors.bocpd_threshold
    )
    estimated = pelt(series.y, cfg.detectors.pelt_penalty)
    binseg = binary_segmentation(series.y, cfg.detectors.pelt_penalty)

    cols = st.columns(3)
    cols[0].metric("CUSUM delay", _fmt(cusum_result.first_alarm_from(location), location))
    cols[1].metric("BOCPD delay", _fmt(bocpd_result.first_alarm_from(location), location))
    cols[2].metric("PELT nearest break", str(estimated))
    st.pyplot(
        plot_detector(
            series.y,
            cusum_result,
            series.changepoints,
            threshold=cfg.detectors.cusum_h,
            stat_label="CUSUM",
            title="CUSUM",
        )
    )
    st.pyplot(plot_runlength(bocpd(series.y, cfg.detectors.bocpd_lambda), series.changepoints))
    st.caption(f"PELT breaks: {estimated}    binary segmentation: {binseg}")

else:
    location = cfg.mean_shift.location if cfg.mean_shift.location < n else n // 2
    delta = st.slider("level jump (delta)", 0.5, 6.0, cfg.mean_shift.delta, step=0.5)
    h = st.slider("CUSUM bound h", 1.0, 14.0, cfg.detectors.cusum_h, step=0.5)
    k = st.slider("moving-average threshold k", 0.5, 3.0, cfg.detectors.ma_k, step=0.25)
    change = generate.mean_shift(n, location, delta, noise, seed=seed)
    null = generate.no_change(n, noise, seed=seed + 1)

    cusum_delay = detection_delay(
        cusum_detect(change.y, cfg.detectors.cusum_k, h, cfg.baseline_n).alarms, location
    )
    cusum_fa = false_alarm_rate(
        cusum_detect(null.y, cfg.detectors.cusum_k, h, cfg.baseline_n).alarms, n
    )
    ma_delay = detection_delay(
        ma_detect(change.y, cfg.detectors.ma_window, k, cfg.baseline_n).alarms, location
    )
    ma_fa = false_alarm_rate(
        ma_detect(null.y, cfg.detectors.ma_window, k, cfg.baseline_n).alarms, n
    )
    left, right = st.columns(2)
    left.metric("CUSUM delay", f"{cusum_delay:.0f}", help="periods after the break")
    left.metric("CUSUM false-alarm rate", f"{cusum_fa:.4f}")
    right.metric("moving-average delay", f"{ma_delay:.0f}")
    right.metric("moving-average false-alarm rate", f"{ma_fa:.4f}")
    st.caption(
        "Lower both at once is the goal. The moving average can buy a low false-alarm "
        "rate only with a long delay; CUSUM gets both."
    )
