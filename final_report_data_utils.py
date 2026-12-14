from __future__ import annotations

from pathlib import Path
from typing import TypedDict, Any
import urllib.request

import numpy as np
import pandas as pd

DATA_DIR = Path("data")
SEED = 2021
HOURS_PER_DAY = 24
SPLIT_RATIOS = (0.7, 0.1, 0.2)   # train / validation / test, the defaults of split_time_series_data
ETTH1_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"


class Season(TypedDict):
    period: int
    amplitude: float


###################### Data loading utilities ######################
def read_csu_weather() -> pd.DataFrame:
    """
    The CSU file has two header rows (names, then units), a 'Dir' column name used twice
    (wind and gust direction), and '***' for readings the station missed.

    The station also skipped approx. 270 whole hours (10 outages of up to 2 days, plus both
    Feb 29ths). We put the data on a complete hourly grid so that "24 steps back" is
    always "one day back", which the seasonal structure depends on. Missing readings
    are filled by linear interpolation in time, which is safer than 0 for channels like
    pressure (about 25 inHg) where a 0 would be a huge fake spike.

    The data is included with our repo because it is small and we curated it by ourselves
    (it is not simply one download).
    """
    path = DATA_DIR / "csu_weather_2020_2025_dates.csv"
    df = pd.read_csv(path, skiprows=[1], na_values=["***"])
    df.columns = ["Date", "Time", "Temp", "RH", "DewPt", "Wind", "WindDir",
                  "Gust", "GustDir", "Press", "Solar", "Prec"]
    df.index = pd.to_datetime(df.pop("Date") + " " + df.pop("Time"))
    df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq="h"))
    df.index.name = "date"
    return df.interpolate(method="time", limit_direction="both")


def load_etth1() -> pd.DataFrame:
    """
    ETTh1 (Zhou et al., 2021): hourly readings from an electricity transformer,
    Jul 2016 to Jun 2018. OT (oil temperature) is the usual target channel.
    Downloaded once into data/ (data/*.csv is not committed).
    """
    path = DATA_DIR / "ETTh1.csv"
    if not path.exists():
        urllib.request.urlretrieve(ETTH1_URL, path)
    return pd.read_csv(path, index_col="date", parse_dates=True)


def split_parts(series: pd.Series) -> dict[str, pd.Series]:
    """Cut a series where split_time_series_data does: 70% train, 10% validation, 20% test."""
    n = len(series)
    train_len = int(n * SPLIT_RATIOS[0])
    val_len = train_len + int(n * SPLIT_RATIOS[1])
    return {"train": series.iloc[:train_len], "validation": series.iloc[train_len:val_len], "test": series.iloc[val_len:]}


def make_synthetic_decomposed_series(n_steps=HOURS_PER_DAY * 28, trend=0.0, seasons: list[Season] = [], noise=0.0, seed=SEED) -> dict[str, Any]:
    """
    An hourly synthetic series built from parts we control exactly.

    trend:   total rise over the whole series (a straight line)
    seasons: list of (period, amplitude): a sine wave repeating every `period` steps
    noise:   standard deviation of independent Gaussian noise at each step

    Returns a dict of the separate parts plus their sum under "series".
    """
    t = np.arange(n_steps)
    rng = np.random.default_rng(seed)
    parts = {"trend": trend * t / n_steps}
    for season in seasons:
        period, amplitude = season["period"], season["amplitude"]
        parts[f"season ({period} steps)"] = amplitude * np.sin(2 * np.pi * t / period)
    parts["noise"] = noise * rng.standard_normal(n_steps)
    parts["series"] = sum(parts.values())
    return parts


def _ar1(innov: np.ndarray, phi: float) -> np.ndarray:
        """AR(1) filter: x[t] = phi * x[t-1] + innov[t]."""
        out = np.empty_like(innov)
        acc = 0.0
        for i, e in enumerate(innov):
            acc = phi * acc + e
            out[i] = acc
        return out


def generate_realistic_series(
    noise: float = 0.1,
    period: int = 24,
    trend: float = 0.0,
    trend_start: float = 0.8,
    trend_ramp_steps: int = 0,
    frequency_modulation_depth: float = 0.0,
    frequency_modulation_cycles: float = 50.0,
) -> np.ndarray:
    """
    Generate a messy, realistic-looking series of shape (NUM_STEPS, 1).

    noise:            std dev of the (autocorrelated, heavy-tailed) noise, x AMPLITUDE.
    period:           steps per main cycle (24 is a daily cycle for hourly data).
    trend:            amount the series rises from `trend_start` onward. 0 means no trend.
    trend_start:      where the trend begins, as a fraction of NUM_STEPS. The default
                      0.8 is where the test split starts with (0.7, 0.1, 0.2) split
                      ratios, so only the test data has the trend.
    trend_ramp_steps: 0 jumps up abruptly (a step); otherwise the trend rises
                      linearly over this many steps.
    frequency_modulation_depth:   how far the frequency of the cycle swings; 0 = fixed period.
                      With period=24, 0.3 makes the period drift between ~18 and ~34 steps
                      and back (24/1.3 and 24/.7, respectively). Must be in [0, 1).
    frequency_modulation_cycles:  length of one full speed-up-and-slow-down swing, in periods.

    Compared with "sine + iid Gaussian noise", this adds:
      * a weekly cycle, slowly modulated amplitude and slow drift
      * noise that is autocorrelated, heavy-tailed, and whose scale wanders over
        time (stochastic volatility) and grows with the signal magnitude
      * spikes at recurring phases of the cycle with random height, occasional
        misses, small timing jitter, and a fast-rise / exponential-decay shape
      * rare random anomalies (single-point outliers)
      * clipped (flattened) peaks and troughs, plus stuck-sensor flat segments
      * optional frequency modulation: a second, slow sine speeds up and slows down
        the cycles, so the period stretches and shrinks over time

    The trend is applied *after* saturation so it stays visible instead of being
    flattened away by the clip.
    """
    # NOTE: These constants define the "realistic" behavior of the series, as I
    # call it. They are set here instead of parameters to keep the interface clean.
    # --- series shape ---
    NUM_STEPS = 50_000
    AMPLITUDE = 1.0
    # --- seasonality ---
    WEEKLY_AMP = 0.3          # weekly cycle (period * 7 steps), x AMPLITUDE
    AMP_MOD = 0.15            # slow +/- modulation of the daily amplitude
    WANDER = 0.15             # slow low-frequency drift (std, x AMPLITUDE)
    # --- noise character ---
    AR_COEF = 0.7             # autocorrelation of the noise (0 = white)
    TAIL_DF = 4.0             # Student-t dof of innovations (small = heavier tails)
    VOL_SIGMA = 0.5           # how much the noise level itself fluctuates
    VOL_PERSISTENCE = 0.995   # how slowly the noise level changes
    SIGNAL_COUPLING = 0.5     # noise grows where |signal| is large
    # --- recurring spikes (e.g. rush hour, nightly batch job) ---
    SPIKE_PHASES = (0.33, 0.75)  # fractions of `period`
    SPIKE_PROB = 0.8          # chance a given spike occurs in a given cycle
    SPIKE_SCALE = 1.2         # typical height, x AMPLITUDE
    SPIKE_DECAY = 2.0         # decay time constant in steps
    SPIKE_JITTER = 1          # +/- steps of timing jitter
    # --- random one-off anomalies ---
    ANOMALY_RATE = 3e-4       # per step
    ANOMALY_SCALE = 3.0       # x AMPLITUDE
    # --- sensor saturation / dropouts ---
    CLIP_HIGH = 1.4           # flat-top level, x AMPLITUDE
    CLIP_LOW = -1.6           # flat-bottom level, x AMPLITUDE
    CLIP_JITTER = 0.08        # per-cycle relative variation of the clip level
    FLATLINE_RATE = 2e-4      # per step chance a stuck-sensor segment begins
    FLATLINE_LEN = (6, 48)    # min/max length of a stuck-sensor segment, in steps

    if not 0.0 <= frequency_modulation_depth < 1.0:
        raise ValueError(f"frequency_modulation_depth must be in [0, 1), got {frequency_modulation_depth}")

    rng = np.random.default_rng(SEED)
    t = np.arange(NUM_STEPS)

    # ---- frequency modulation -----------------------------------------------
    # `phase_clock` ticks at `inst_freq` per step. Everything locked to the cycle
    # (sines, per-cycle modulation, spikes) runs on `phase_clock`; noise, drift and
    # the trend stay on real time `t`. Integrating the instantaneous frequency
    # (cumsum) keeps the phase continuous. With frequency_modulation_depth=0, phase_clock == t.
    inst_freq = 1.0 + frequency_modulation_depth * np.sin(2 * np.pi * t / (frequency_modulation_cycles * period))
    phase_clock = np.concatenate([[0.0], np.cumsum(inst_freq[:-1])])

    n_cycles = int(phase_clock[-1] // period) + 2
    cycle = (phase_clock // period).astype(int)

    # ---- clean signal -----------------------------------------------------
    # Slow amplitude modulation: smooth random curve sampled per cycle.
    am = _ar1(rng.standard_normal(n_cycles), 0.95)
    am = am / (am.std() + 1e-12)
    amp_t = AMPLITUDE * (1.0 + AMP_MOD * am[cycle])

    daily = amp_t * np.sin(2 * np.pi * phase_clock / period)
    weekly = AMPLITUDE * WEEKLY_AMP * np.sin(2 * np.pi * phase_clock / (period * 7) + rng.uniform(0, 2 * np.pi))

    drift = _ar1(rng.standard_normal(NUM_STEPS), 0.9995)
    drift = AMPLITUDE * WANDER * drift / (drift.std() + 1e-12)

    signal = daily + weekly + drift

    # ---- noise: autocorrelated, heavy-tailed, time-varying scale -----------
    scale = np.sqrt(TAIL_DF / (TAIL_DF - 2)) if TAIL_DF > 2 else 1.0
    e = rng.standard_t(TAIL_DF, NUM_STEPS) / scale              # unit variance
    n = _ar1(np.sqrt(1 - AR_COEF**2) * e, AR_COEF)              # unit variance, AR(1)

    log_vol = _ar1(np.sqrt(1 - VOL_PERSISTENCE**2) * rng.standard_normal(NUM_STEPS), VOL_PERSISTENCE)
    vol = np.exp(VOL_SIGMA * log_vol - 0.5 * VOL_SIGMA**2)      # mean ~1
    coupling = 1.0 + SIGNAL_COUPLING * np.abs(daily) / AMPLITUDE

    x = signal + noise * vol * coupling * n

    # ---- recurring spikes -------------------------------------------------
    impulses = np.zeros(NUM_STEPS + 1)
    for phase in SPIKE_PHASES:
        # first step at which the phase clock reaches this phase of each cycle;
        # targets past the end extrapolate (not clamp) so jitter can't pull them back in
        target = np.arange(n_cycles) * period + round(phase * period)
        past_end = target > phase_clock[-1]
        base = np.searchsorted(phase_clock, target)
        base[past_end] = NUM_STEPS - 1 + np.ceil(target[past_end] - phase_clock[-1]).astype(int)
        base = base + rng.integers(-SPIKE_JITTER, SPIKE_JITTER + 1, n_cycles)
        occurs = rng.random(n_cycles) < SPIKE_PROB
        heights = SPIKE_SCALE * AMPLITUDE * rng.lognormal(0.0, 0.4, n_cycles)
        ok = occurs & (base >= 0) & (base < NUM_STEPS)
        np.add.at(impulses, base[ok], heights[ok])
    decay = max(SPIKE_DECAY, 1e-3)
    kernel = np.exp(-np.arange(int(8 * decay) + 1) / decay)
    x += np.convolve(impulses[:NUM_STEPS], kernel)[:NUM_STEPS]

    # ---- one-off anomalies --------------------------------------------------
    k = rng.poisson(ANOMALY_RATE * NUM_STEPS)
    if k:
        pos = rng.integers(0, NUM_STEPS, k)
        x[pos] += rng.choice([-1, 1], k) * ANOMALY_SCALE * AMPLITUDE * (0.5 + rng.random(k))

    # ---- saturation: flatten peaks/troughs (level varies slightly per cycle) -
    hi = CLIP_HIGH * AMPLITUDE * (1 + CLIP_JITTER * rng.standard_normal(n_cycles))[cycle]
    x = np.minimum(x, hi)
    lo = CLIP_LOW * AMPLITUDE * (1 + CLIP_JITTER * rng.standard_normal(n_cycles))[cycle]
    x = np.maximum(x, lo)

    # ---- stuck-sensor flat segments -----------------------------------------
    for s in np.flatnonzero(rng.random(NUM_STEPS) < FLATLINE_RATE):
        length = rng.integers(FLATLINE_LEN[0], FLATLINE_LEN[1] + 1)
        x[s : s + length] = x[s]

    # ---- trend (after saturation, so it stays visible) ----------------------
    start = int(trend_start * NUM_STEPS)
    level = np.zeros(NUM_STEPS)
    if trend_ramp_steps > 0:
        level = trend * np.clip((t - start) / trend_ramp_steps, 0.0, 1.0)
    else:
        level[start:] = trend

    return (x + level)[:, None]
