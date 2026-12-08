"""Stage 1: data audit, input-window test, and tree input-representation test.

All comparisons are scored on the validation split (next-hour horizon).
Models are fitted on the first 85% of training targets; early stopping uses
the last 15% of training targets, so the validation split is used only for
comparison. The test split is not touched in this stage.

Run from src/:  ../.venv/Scripts/python.exe stage1.py
"""

import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor

from pipeline import CAL, RESULTS, STEP_FEATURES, Dataset, environment, metrics

OUT = RESULTS / "stage1"
WINDOWS = [12, 24, 48, 168]
LSTM_SEEDS = [0, 1, 2]
TREE_SEED = 0
torch.set_num_threads(os.cpu_count())

LGB_PARAMS = dict(n_estimators=3000, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                  random_state=TREE_SEED, n_jobs=os.cpu_count(), deterministic=True,
                  force_row_wise=True, verbose=-1)
RF_PARAMS = dict(n_estimators=200, max_depth=12, random_state=TREE_SEED, n_jobs=-1)
LSTM_CFG = dict(hidden1=64, hidden2=32, dropout=0.2, lr=1e-3, batch=64, max_epochs=60, patience=8)


class SeqRegressor(nn.Module):
    """Two stacked LSTM layers; the last hidden state is joined with target-hour calendar features."""

    def __init__(self, n_feat, n_static, hidden1, hidden2, dropout):
        super().__init__()
        self.r1 = nn.LSTM(n_feat, hidden1, batch_first=True)
        self.r2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden2 + n_static, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, s):
        o, _ = self.r1(x)
        o, _ = self.r2(self.drop(o))
        return self.head(torch.cat([self.drop(o[:, -1]), s], 1)).squeeze(-1)


def run_lgb(Xfit, yfit, Xes, yes, Xval):
    t0 = time.perf_counter()
    m = lgb.LGBMRegressor(**LGB_PARAMS)
    m.fit(Xfit, yfit, eval_set=[(Xes, yes)], callbacks=[lgb.early_stopping(100, verbose=False)])
    t1 = time.perf_counter()
    p = m.predict(Xval)
    return p, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1, "best_iteration": int(m.best_iteration_)}


def run_rf(Xfit, yfit, Xval):
    t0 = time.perf_counter()
    m = RandomForestRegressor(**RF_PARAMS).fit(Xfit, yfit)
    t1 = time.perf_counter()
    p = m.predict(Xval)
    return p, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1}


def run_lstm(d, window, seed, jfit, jes, jval):
    torch.manual_seed(seed)
    np.random.seed(seed)
    F = torch.from_numpy(d.scaled_steps())
    offs = torch.arange(-window + 1, 1)
    ys = torch.from_numpy(d.scaled_target(d.y).astype(np.float32))
    cal = torch.from_numpy(d.frame[CAL].to_numpy(np.float32))

    def batch(j):
        j = torch.as_tensor(j)
        return F[(j - 1)[:, None] + offs[None, :]], cal[j], ys[j]

    c = LSTM_CFG
    model = SeqRegressor(len(STEP_FEATURES), len(CAL), c["hidden1"], c["hidden2"], c["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    loss_fn = nn.MSELoss()
    Xes, Ses, yes = batch(jes)
    best, best_state, wait, epochs = float("inf"), None, c["patience"], 0
    t0 = time.perf_counter()
    for epoch in range(c["max_epochs"]):
        model.train()
        perm = np.random.permutation(len(jfit))
        for k in range(0, len(perm), c["batch"]):
            x, s, y = batch(jfit[perm[k:k + c["batch"]]])
            opt.zero_grad()
            loss_fn(model(x, s), y).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xes, Ses), yes).item()
        epochs = epoch + 1
        if v < best - 1e-6:
            best, best_state, wait = v, {k: t.clone() for k, t in model.state_dict().items()}, c["patience"]
        else:
            wait -= 1
            if wait == 0:
                break
    model.load_state_dict(best_state)
    t1 = time.perf_counter()
    with torch.no_grad():
        x, s, _ = batch(jval)
        p = d.unscale_target(model(x, s).numpy())
    return p, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1, "epochs": epochs}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    d = Dataset()
    jfit, jes = d.targets("train", inner="fit"), d.targets("train", inner="es")
    jval = d.targets("val")
    yval = d.y[jval]

    rows = []
    for name, j in [("train_fit", jfit), ("train_early_stop", jes), ("val", jval), ("test", d.targets("test"))]:
        rows += [{"timestamp": d.index[k], "set": name} for k in j]
    pd.DataFrame(rows).to_csv(OUT / "split_targets_h1.csv", index=False)

    # 1) input-window test
    window_results = []
    for w in WINDOWS:
        p, info = run_lgb(d.flat_window(jfit, w), d.y[jfit], d.flat_window(jes, w), d.y[jes], d.flat_window(jval, w))
        window_results.append({"model": "LightGBM (flattened window)", "window": w, "seed": TREE_SEED,
                               **metrics(yval, p), **info})
        print(window_results[-1])
        for seed in LSTM_SEEDS:
            p, info = run_lstm(d, w, seed, jfit, jes, jval)
            window_results.append({"model": "LSTM", "window": w, "seed": seed, **metrics(yval, p), **info})
            print(window_results[-1])
    (OUT / "window_test.json").write_text(json.dumps(window_results, indent=2))

    # 2) tree input-representation test (24-hour window for the flattened representation)
    reps = {
        "flattened 24h window (368 features)": lambda j: d.flat_window(j, 24),
        "lag features (23 features)": lambda j: d.lag_features(j).to_numpy(),
    }
    rep_results = []
    for rep, build in reps.items():
        Xfit, Xes, Xval = build(jfit), build(jes), build(jval)
        p, info = run_lgb(Xfit, d.y[jfit], Xes, d.y[jes], Xval)
        rep_results.append({"model": "LightGBM", "representation": rep, **metrics(yval, p), **info})
        print(rep_results[-1])
        p, info = run_rf(Xfit, d.y[jfit], Xval)
        rep_results.append({"model": "Random forest", "representation": rep, **metrics(yval, p), **info})
        print(rep_results[-1])
    (OUT / "representation_test.json").write_text(json.dumps(rep_results, indent=2))

    log = {
        "environment": environment(), "audit": d.audit,
        "targets": {"train_fit": len(jfit), "train_early_stop": len(jes), "val": len(jval),
                    "test": len(d.targets("test"))},
        "config": {"windows": WINDOWS, "lstm_seeds": LSTM_SEEDS, "tree_seed": TREE_SEED,
                   "lightgbm": LGB_PARAMS, "random_forest": RF_PARAMS, "lstm": LSTM_CFG,
                   "lightgbm_early_stopping_rounds": 100},
        "timing_method": "time.perf_counter wall clock, single run per configuration",
        "total_runtime_s": round(time.perf_counter() - t_start, 1),
    }
    (OUT / "run_log.json").write_text(json.dumps(log, indent=2, default=str))
    print("done in", log["total_runtime_s"], "s")


if __name__ == "__main__":
    main()
