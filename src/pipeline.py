"""Leakage-free data pipeline shared by all stages.

Order of operations: load minutes -> hourly means -> chronological 70/15/15
split -> causal forward-fill (each split filled only from its own past and
earlier splits) -> calendar features -> train-only scaling -> samples.

Imputed hours may appear as model inputs but are never used as targets,
for training or for evaluation.
"""

import os
import platform
import time
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_TXT = ROOT / "datasets" / "raw" / "household_power_consumption.txt"
RESULTS = ROOT / "results"

TARGET = "Global_active_power"
ELEC = [
    "Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend", "month_sin", "month_cos", "holiday"]
STEP_FEATURES = ELEC + CAL
MIN_MINUTES_PER_HOUR = 30
SPLIT_FRACTIONS = (0.70, 0.15)
MAX_HISTORY = 168
INNER_ES_FRACTION = 0.15


# ---------------------------------------------------------------- loading
def load_minutes(path=RAW_TXT):
    df = pd.read_csv(path, sep=";", na_values=["?"], low_memory=False)
    idx = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df[ELEC].astype("float64").set_index(idx).sort_index()
    if not df.index.is_unique:
        raise ValueError("Duplicate timestamps in raw file")
    grid = pd.date_range(df.index.min(), df.index.max(), freq="min")
    audit = {
        "raw_rows": int(len(df)),
        "first_timestamp": str(df.index.min()),
        "last_timestamp": str(df.index.max()),
        "absent_minute_timestamps": int(len(grid) - len(df)),
        "rows_with_missing_values": int(df.isna().any(axis=1).sum()),
    }
    df = df.reindex(grid)
    audit["minutes_missing_after_regridding"] = int(df[TARGET].isna().sum())
    audit["minutes_missing_pct"] = round(100 * audit["minutes_missing_after_regridding"] / len(df), 3)
    return df, audit


def to_hourly(minutes, freq="1h"):
    """Period means (hourly by default); periods with fewer than half their minutes observed become NaN.

    Audit keys keep the name 'hours' for the hourly default; for other freqs they count periods.
    """
    per = int(pd.Timedelta(freq).total_seconds() // 60)
    min_obs = MIN_MINUTES_PER_HOUR * per // 60
    g = minutes.resample(freq)
    hourly = g.mean()
    n_obs = g[TARGET].count()
    hourly[n_obs < min_obs] = np.nan
    first = hourly[TARGET].first_valid_index()          # drop leading empty periods (cannot be filled causally)
    lead = int((hourly.index < first).sum())
    hourly, n_obs = hourly.loc[first:], n_obs.loc[first:]
    audit = {
        "freq": freq, "leading_periods_dropped": lead,
        "hours_total": int(len(hourly)),
        "hours_fully_observed": int((n_obs == per).sum()),
        "hours_partial_kept": int(((n_obs >= min_obs) & (n_obs < per)).sum()),
        "hours_set_missing": int((n_obs < min_obs).sum()),
    }
    return hourly, audit


# ---------------------------------------------------------------- split + impute
def split_bounds(n, fractions=SPLIT_FRACTIONS):
    a = int(n * fractions[0])
    b = int(n * (fractions[0] + fractions[1]))
    return {"train": (0, a), "val": (a, b), "test": (b, n)}


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def impute_causal(hourly, bounds):
    """Forward-fill each split in time order, seeded only by already-processed (earlier) data."""
    missing = hourly[TARGET].isna().to_numpy()
    parts, audit, carry = [], {}, None
    for name in ["train", "val", "test"]:
        s, e = bounds[name]
        seg = hourly.iloc[s:e]
        filled = (pd.concat([carry, seg]) if carry is not None else seg).ffill()
        if carry is not None:
            filled = filled.iloc[1:]
        if filled[TARGET].isna().any():
            raise ValueError(f"{name}: leading NaNs cannot be filled causally")
        parts.append(filled)
        carry = filled.iloc[[-1]]
        m = missing[s:e]
        audit[name] = {
            "start": str(seg.index[0]), "end": str(seg.index[-1]), "hours": int(e - s),
            "hours_imputed": int(m.sum()), "pct_imputed": round(100 * m.mean(), 3),
            "longest_imputed_gap_hours": longest_run(m),
        }
    return pd.concat(parts), missing, audit


# ---------------------------------------------------------------- features
def calendar(index):
    idx = pd.DatetimeIndex(index)
    fr = holidays.France(years=range(idx.year.min(), idx.year.max() + 1))
    h = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    d, m = idx.dayofweek.to_numpy(), idx.month.to_numpy()
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
        "dow_sin": np.sin(2 * np.pi * d / 7), "dow_cos": np.cos(2 * np.pi * d / 7),
        "weekend": (d >= 5).astype(float),
        "month_sin": np.sin(2 * np.pi * (m - 1) / 12), "month_cos": np.cos(2 * np.pi * (m - 1) / 12),
        "holiday": np.array([ts.date() in fr for ts in idx], dtype=float),
    }, index=idx)


class Dataset:
    """Holds the imputed hourly frame and builds samples for any window/horizon."""

    def __init__(self, path=RAW_TXT, freq="1h"):
        t0 = time.perf_counter()
        self.freq = freq
        self.sph = int(pd.Timedelta("1h") / pd.Timedelta(freq))   # steps per hour
        self.max_hist = MAX_HISTORY * self.sph
        minutes, a_raw = load_minutes(path)
        hourly, a_hour = to_hourly(minutes, freq)
        self.bounds = split_bounds(len(hourly))
        imputed, self.missing, a_split = impute_causal(hourly, self.bounds)
        self.frame = pd.concat([imputed[ELEC], calendar(imputed.index)], axis=1)[STEP_FEATURES]
        self.index = self.frame.index
        self.y = self.frame[TARGET].to_numpy()
        tr_end = self.bounds["train"][1]
        self.mean = self.frame.iloc[:tr_end].mean()
        self.std = self.frame.iloc[:tr_end].std().replace(0, 1.0)
        self.audit = {"raw": a_raw, "hourly": a_hour, "splits": a_split,
                      "load_seconds": round(time.perf_counter() - t0, 1)}

    def targets(self, split, horizon=1, inner=None):
        """Target positions j in `split` with full MAX_HISTORY of past inputs and an observed (not imputed) value.

        inner='fit' / 'es' further splits the train targets chronologically for early stopping.
        """
        s, e = self.bounds[split]
        j = np.arange(max(s, self.max_hist - 1 + horizon), e)
        j = j[~self.missing[j]]
        if inner is not None:
            cut = int(len(j) * (1 - INNER_ES_FRACTION))
            j = j[:cut] if inner == "fit" else j[cut:]
        return j

    def scaled_steps(self):
        return ((self.frame - self.mean) / self.std).to_numpy(np.float32)

    def scaled_target(self, values):
        return (values - self.mean[TARGET]) / self.std[TARGET]

    def unscale_target(self, values):
        return values * self.std[TARGET] + self.mean[TARGET]

    def target_calendar(self, j):
        return self.frame[CAL].to_numpy(np.float32)[j]

    # ------------- tree representations
    def flat_window(self, j, window, horizon=1):
        """Representation A: flattened window of all step features ending at origin i=j-h, plus target-hour calendar."""
        F = self.frame.to_numpy(np.float32)
        i = j - horizon
        offs = np.arange(-window + 1, 1)
        X = F[i[:, None] + offs[None, :]].reshape(len(j), -1)
        return np.hstack([X, self.target_calendar(j)])

    def flat_names(self, window):
        return [f"{c}_t-{window - 1 - k}" for k in range(window) for c in STEP_FEATURES] + [f"target_{c}" for c in CAL]

    def lag_features(self, j, horizon=1):
        """Representation B: target lags, rolling stats, other channels at origin, target-hour calendar."""
        y = pd.Series(self.y)
        i = j - horizon
        day, week = 24 * self.sph, 168 * self.sph
        cols = {
            "lag_origin_0": self.y[i], "lag_origin_1": self.y[i - 1], "lag_origin_2": self.y[i - 2],
            "lag_target_168": self.y[j - week],
        }
        if horizon <= day:
            cols["lag_target_24"] = self.y[j - day]
        for w, steps in ((24, day), (168, week)):
            r = y.rolling(steps)
            cols[f"roll{w}_mean"] = r.mean().to_numpy()[i]
            cols[f"roll{w}_std"] = r.std().to_numpy()[i]
        for c in ELEC[1:]:
            cols[f"{c}_origin"] = self.frame[c].to_numpy()[i]
        X = pd.DataFrame(cols)
        for k, c in enumerate(CAL):
            X[f"target_{c}"] = self.target_calendar(j)[:, k]
        return X


# ---------------------------------------------------------------- metrics
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    peak = y >= np.percentile(y, 75)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
        "WAPE_pct": float(100 * np.sum(np.abs(err)) / np.sum(np.abs(y))),
        "bias": float(np.mean(err)),
        "peak_MAE": float(np.mean(np.abs(err[peak]))),
        "peak_bias": float(np.mean(err[peak])),
        "n": int(len(y)),
    }


def environment():
    import holidays as hol
    import lightgbm
    import sklearn
    import torch
    cpu = platform.processor()
    try:
        import subprocess
        cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip() or cpu
    except Exception:
        pass
    try:
        import psutil
        ram = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except ImportError:
        ram = None
    return {
        "cpu": cpu, "logical_cpus": os.cpu_count(), "ram_gb": ram, "os": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "lightgbm": lightgbm.__version__, "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(), "holidays": hol.__version__,
    }
