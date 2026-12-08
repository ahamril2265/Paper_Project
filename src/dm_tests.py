"""Standalone Diebold-Mariano tests on the saved Stage 4 test predictions (reviewer D7).

Loss: absolute error. Variance: HAC with h-1 autocovariance lags. Harvey-Leybourne-Newbold
small-sample correction; two-sided p-value from t(n-1). A negative statistic means the first
model is more accurate. Each seed is tested separately.

Usage from src/:
  ../.venv/Scripts/python.exe dm_tests.py                       # best standard model vs all, every horizon
  ../.venv/Scripts/python.exe dm_tests.py --h 1 --a LightGBM --b GRU
"""

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from pipeline import RESULTS, Dataset

S4 = RESULTS / "stage4"
STANDARD = ["Random forest", "LightGBM", "XGBoost", "CatBoost", "GRU", "LSTM", "TCN",
            "PatchTST-style Transformer", "Naive", "Seasonal naive"]


def dm_test(y, p1, p2, h):
    dlt = np.abs(y - p1) - np.abs(y - p2)
    n, mu = len(dlt), dlt.mean()
    dc = dlt - mu
    gamma = [np.dot(dc[k:], dc[:n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        var = gamma[0] / n
    stat = mu / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def column(P, model, seed):
    c = f"{model} | s{seed}"
    return P[c] if c in P else P[f"{model} | s0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, nargs="*", default=[1, 3, 6, 24])
    ap.add_argument("--a")
    ap.add_argument("--b")
    args = ap.parse_args()
    d = Dataset()
    for h in args.h:
        P = pd.read_csv(S4 / f"test_predictions_h{h}.csv", index_col=0)
        y = d.y[d.targets("test", h)]
        assert len(y) == len(P), "prediction file does not match test targets"
        if args.a:
            pairs = [(args.a, args.b)]
        else:
            mae = {m: np.mean([np.mean(np.abs(y - column(P, m, s))) for s in (0, 1, 2)]) for m in STANDARD}
            best = min(mae, key=mae.get)
            pairs = [(best, m) for m in STANDARD if m != best]
        for a, b in pairs:
            res = [dm_test(y, column(P, a, s).to_numpy(), column(P, b, s).to_numpy(), h) for s in (0, 1, 2)]
            print(f"h={h:2d}  {a} vs {b}:  DM " + ", ".join(f"{st:+.2f} (p={p:.4f})" for st, p in res))


if __name__ == "__main__":
    main()
