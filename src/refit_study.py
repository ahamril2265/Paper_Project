"""Second dataset (reviewer E1): REFIT Electrical Load Measurements (Cleaned), Houses 1-5.

Source: Zenodo record 5063428 (doi:10.5281/zenodo.5063428), CC BY 4.0; Murray, Stankovic and Stankovic,
Sci. Data 4, 160122 (2017), doi:10.1038/sdata.2016.122. Houses 1-5 = the first five house IDs (fixed before
any result was seen).

Protocol is the main study's, applied to each house separately:
  * 8-second readings (W) -> 1-minute means (kW). Exact zeros in the aggregate are treated as missing,
    because the cleaned release sets gaps longer than 2 minutes to 0 W.
  * hourly means; an hour with fewer than 30 observed minutes is missing.
  * chronological 70/15/15 split BEFORE imputation; causal forward-fill inside each split;
    scaler fitted on train rows only; imputed hours never used as targets.
  * inputs: previous 24 h of the aggregate and the nine appliance channels + calendar features
    (UK England-and-Wales bank holidays). REFIT has no voltage, current or reactive power.
  * tuning: 50 Optuna TPE trials per model (sampler seed 0), validation MAE, next hour; trees fitted on
    the first 85% of train targets, early stopping on the last 15%; neural trials pruned by MedianPruner.
  * test: refit on train+val (85% fit / 15% early stopping) with seeds 0, 1, 2 at horizons 1 h and 24 h;
    hyperparameters tuned at 1 h reused for 24 h; LightGBM tau=0.5 (quantile) also refitted.
  * Diebold-Mariano: best model vs every other, absolute-error loss, HAC lag h-1, HLN correction, per seed.

Run from src/:  ../.venv-gpu/Scripts/python.exe refit_study.py --houses 1 2 3 4 5 [--smoke]
Writes results/refit/house{N}/ (resumable per model).
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import holidays
import numpy as np
import optuna
import pandas as pd
import torch

import pipeline
import stage2
from pipeline import CAL, RESULTS, ROOT, impute_causal, metrics, split_bounds, to_hourly
from stage2 import NEURAL, TREES, build_net, fit_tree, space
from stage3 import DEV, fit_lgb, sync
from stage4 import Seq, dm_test, inner_split, naive, regimes

RAW = Path(os.environ.get("REFIT_RAW", ROOT / "datasets" / "raw" / "refit"))   # override only for smoke tests
OUT = RESULTS / "refit"
WINDOW = 24
SEEDS = [0, 1, 2]
SAMPLER_SEED = 0
HORIZONS = [1, 24]
MAX_EPOCHS, PATIENCE = 60, 8
TARGET = "Aggregate"
optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


# ================================================================ data
def load_minutes(house):
    path = RAW / f"CLEAN_House{house}.csv"
    head = pd.read_csv(path, nrows=0).columns
    chans = [c for c in head if c == TARGET or c.startswith("Appliance")]
    df = pd.read_csv(path, usecols=["Time"] + chans, parse_dates=["Time"]).set_index("Time").sort_index()
    raw_rows = len(df)
    dup = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated()]
    zeros = int((df[TARGET] == 0).sum())
    df.loc[df[TARGET] == 0, :] = np.nan                    # cleaned release writes 0 W for gaps > 2 min
    m = df.resample("min").mean() / 1000.0                 # W -> kW
    grid = pd.date_range(m.index.min(), m.index.max(), freq="min")
    m = m.reindex(grid)
    audit = {"file": path.name, "raw_rows": raw_rows, "duplicate_timestamps_dropped": dup,
             "aggregate_exact_zero_readings_set_missing": zeros,
             "first_timestamp": str(df.index.min()), "last_timestamp": str(df.index.max()),
             "minutes_total": int(len(m)), "minutes_missing": int(m[TARGET].isna().sum()),
             "minutes_missing_pct": round(100 * m[TARGET].isna().mean(), 3), "channels": chans}
    return m, chans, audit


def calendar_uk(index):
    idx = pd.DatetimeIndex(index)
    hol = holidays.UnitedKingdom(subdiv="ENG", years=range(idx.year.min(), idx.year.max() + 1))
    h = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    d, mo = idx.dayofweek.to_numpy(), idx.month.to_numpy()
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
        "dow_sin": np.sin(2 * np.pi * d / 7), "dow_cos": np.cos(2 * np.pi * d / 7),
        "weekend": (d >= 5).astype(float),
        "month_sin": np.sin(2 * np.pi * (mo - 1) / 12), "month_cos": np.cos(2 * np.pi * (mo - 1) / 12),
        "holiday": np.array([ts.date() in hol for ts in idx], dtype=float),
    }, index=idx)


class RefitDataset(pipeline.Dataset):
    """Same interface as pipeline.Dataset (hourly), built from one REFIT house."""

    def __init__(self, house):
        t0 = time.perf_counter()
        self.freq, self.sph, self.max_hist = "1h", 1, pipeline.MAX_HISTORY
        minutes, self.channels, a_raw = load_minutes(house)
        pipeline.TARGET = TARGET                            # to_hourly / impute_causal read the module target
        try:
            hourly, a_hour = to_hourly(minutes, "1h")
            self.bounds = split_bounds(len(hourly))
            imputed, self.missing, a_split = impute_causal(hourly, self.bounds)
        finally:
            pipeline.TARGET = "Global_active_power"
        self.step_features = self.channels + CAL
        self.frame = pd.concat([imputed[self.channels], calendar_uk(imputed.index)], axis=1)[self.step_features]
        self.index = self.frame.index
        self.y = self.frame[TARGET].to_numpy()
        tr_end = self.bounds["train"][1]
        self.mean = self.frame.iloc[:tr_end].mean()
        self.std = self.frame.iloc[:tr_end].std().replace(0, 1.0)
        self.audit = {"raw": a_raw, "hourly": a_hour, "splits": a_split, "load_seconds": round(time.perf_counter() - t0, 1)}

    def lag_features(self, j, horizon=1):
        y = pd.Series(self.y)
        i = j - horizon
        cols = {"lag_origin_0": self.y[i], "lag_origin_1": self.y[i - 1], "lag_origin_2": self.y[i - 2],
                "lag_target_168": self.y[j - 168]}
        if horizon <= 24:
            cols["lag_target_24"] = self.y[j - 24]
        for w in (24, 168):
            r = y.rolling(w)
            cols[f"roll{w}_mean"] = r.mean().to_numpy()[i]
            cols[f"roll{w}_std"] = r.std().to_numpy()[i]
        for c in self.channels[1:]:
            cols[f"{c}_origin"] = self.frame[c].to_numpy()[i]
        X = pd.DataFrame(cols)
        for k, c in enumerate(CAL):
            X[f"target_{c}"] = self.target_calendar(j)[:, k]
        return X


class SeqR(Seq):
    """stage4.Seq without the IHEPC column-name assertion (target is the first column here too)."""

    def __init__(self, d, scale_end, window):
        fr = d.frame
        ref = fr.iloc[:scale_end]
        mean, std = ref.mean(), ref.std().replace(0, 1.0)
        assert fr.columns[0] == TARGET
        self.m, self.s = float(mean.iloc[0]), float(std.iloc[0])
        self.F = torch.from_numpy(((fr - mean) / std).to_numpy(np.float32)).to(DEV)
        self.ys = torch.from_numpy(((d.y - self.m) / self.s).astype(np.float32)).to(DEV)
        self.cal = torch.from_numpy(fr[CAL].to_numpy(np.float32)).to(DEV)
        self.offs = torch.arange(-window + 1, 1, device=DEV)
        self.window = window


# ================================================================ neural fit (GPU) with optional Optuna pruning
def fit_net(name, hp, seed, S, jfit, jes, jev, h, max_epochs, trial=None):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rng = np.random.default_rng(seed)
    stage2.WINDOW = S.window
    model = build_net(name, hp).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loss_fn = torch.nn.MSELoss()
    jf = torch.as_tensor(jfit, device=DEV)
    Xe, Se, ye = S.batch(torch.as_tensor(jes, device=DEV), h)
    best, best_state, wait, epochs = float("inf"), None, PATIENCE, 0
    sync(); t0 = time.perf_counter()
    for epoch in range(max_epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(jf)), device=DEV)
        for k in range(0, len(perm), hp["batch"]):
            x, s, y = S.batch(jf[perm[k:k + hp["batch"]]], h)
            opt.zero_grad(); loss_fn(model(x, s), y).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xe, Se), ye).item()
        epochs = epoch + 1
        if trial is not None:
            trial.report(v, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if v < best - 1e-6:
            best, best_state, wait = v, {k: t.clone() for k, t in model.state_dict().items()}, PATIENCE
        else:
            wait -= 1
            if wait == 0:
                break
    model.load_state_dict(best_state)
    sync(); t1 = time.perf_counter()
    with torch.no_grad():
        x, s, _ = S.batch(torch.as_tensor(jev, device=DEV), h)
        pred = model(x, s).cpu().numpy() * S.s + S.m
    sync()
    return pred, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1, "epochs": epochs}


def tree_X(d, J, h):
    return {"j": J, "flat": {k: d.flat_window(j, WINDOW, h) for k, j in J.items()},
            "lag": {k: d.lag_features(j, h).to_numpy() for k, j in J.items()}}


# ================================================================ tuning (validation, next hour)
def tune(d, out, trials, max_epochs):
    tdir = out / "tuning"; tdir.mkdir(parents=True, exist_ok=True)
    J = {"fit": d.targets("train", inner="fit"), "es": d.targets("train", inner="es"), "val": d.targets("val")}
    yv = d.y[J["val"]]
    X = tree_X(d, J, 1)
    S = SeqR(d, d.bounds["train"][1], WINDOW)
    best = {}
    for name in TREES + NEURAL:
        f = tdir / f"{name.replace(' ', '_')}.json"
        if f.exists():
            best[name] = json.loads(f.read_text())["best_params"]; continue
        t0 = time.perf_counter()
        is_tree = name in TREES
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED),
                                    pruner=optuna.pruners.NopPruner() if is_tree else
                                    optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5))

        def objective(trial):
            p = space(trial, name)
            pred, _ = (fit_tree(name, p, 0, X, d) if is_tree else
                       fit_net(name, p, 0, S, J["fit"], J["es"], J["val"], 1, max_epochs, trial))
            return metrics(yv, pred)["MAE"]

        study.optimize(objective, n_trials=trials)
        hist = study.trials_dataframe()
        best[name] = dict(study.best_params)
        f.write_text(json.dumps({"model": name, "n_trials": len(hist), "n_pruned": int((hist["state"] == "PRUNED").sum()),
                                 "best_trial": study.best_trial.number, "best_val_MAE": study.best_value,
                                 "best_params": best[name], "wall_s": time.perf_counter() - t0}, indent=2, default=str))
        print(f"  tuned {name}: val MAE {study.best_value:.4f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return best


# ================================================================ test (refit on train+val)
def test(d, out, best, seeds, max_epochs):
    res_file = out / "test_metrics.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else []
    done = {(r["horizon"], r["model"]) for r in results}
    S = SeqR(d, d.bounds["val"][1], WINDOW)
    for h in HORIZONS:
        jall = np.concatenate([d.targets("train", h), d.targets("val", h)])
        jfit, jes = inner_split(jall)
        jev = d.targets("test", h)
        y = d.y[jev]
        J = {"fit": jfit, "es": jes, "val": jev}
        X = tree_X(d, J, h)
        pred_file = out / f"test_predictions_h{h}.csv"
        preds = pd.read_csv(pred_file, index_col=0).to_dict("list") if pred_file.exists() else {}
        for name in ["Naive", "Seasonal naive"] + TREES + NEURAL + ["LightGBM quantile tau=0.5"]:
            if (h, name) in done:
                continue
            runs = []
            if name in ("Naive", "Seasonal naive"):
                p = naive(d, jev, h, "naive" if name == "Naive" else "seasonal")
                runs.append({"seed": None, **metrics(y, p)}); preds[f"{name} | s0"] = list(p)
            else:
                for seed in seeds:
                    if name in TREES:
                        p, info = fit_tree(name, space(optuna.trial.FixedTrial(best[name]), name), seed, X, d)
                    elif name in NEURAL:
                        p, info = fit_net(name, best[name], seed, S, jfit, jes, jev, h, max_epochs)
                    else:                                   # LightGBM tau=0.5 on the tuned flat/lag input
                        hp = space(optuna.trial.FixedTrial(best["LightGBM"]), "LightGBM")
                        rep = hp["representation"]
                        Xq = {"fit": X[rep]["fit"], "es": X[rep]["es"], "val": X[rep]["val"]}
                        Yq = {"fit": d.y[jfit], "es": d.y[jes]}
                        p, info = fit_lgb_q(hp, seed, Xq, Yq)
                    runs.append({"seed": seed, **metrics(y, p), **info}); preds[f"{name} | s{seed}"] = list(p)
            results.append({"horizon": h, "model": name, "runs": runs,
                            "regimes": [regimes(y, np.asarray(preds[f"{name} | s{r['seed'] or 0}"]), y) for r in runs]})
            res_file.write_text(json.dumps(results, indent=2))
            pd.DataFrame(preds, index=d.index[jev]).to_csv(pred_file)
            print(f"  test h={h} {name}: MAE {np.mean([r['MAE'] for r in runs]):.4f}", flush=True)
        hr = [r for r in results if r["horizon"] == h]
        std = [r for r in hr if r["model"] != "LightGBM quantile tau=0.5"]
        dm = []
        for group, rows in (("standard", std), ("all", hr)):
            mae = {r["model"]: np.mean([x["MAE"] for x in r["runs"]]) for r in rows}
            b = min(mae, key=mae.get)
            for r in rows:
                if r["model"] == b:
                    continue
                for s in seeds:
                    pb = np.asarray(preds.get(f"{b} | s{s}", preds.get(f"{b} | s0")))
                    po = np.asarray(preds.get(f"{r['model']} | s{s}", preds.get(f"{r['model']} | s0")))
                    st, pv = dm_test(y, pb, po, h)
                    dm.append({"group": group, "best": b, "other": r["model"], "seed": s, "DM": st, "p": pv})
        (out / f"dm_h{h}.json").write_text(json.dumps(dm, indent=2))


def fit_lgb_q(hp, seed, X, Y):
    import lightgbm as lgb
    p = {k: v for k, v in hp.items() if k != "representation"}
    m = lgb.LGBMRegressor(**p, objective="quantile", alpha=0.5, n_estimators=3000, subsample_freq=1, random_state=seed,
                          n_jobs=os.cpu_count(), deterministic=True, force_row_wise=True, verbose=-1)
    t0 = time.perf_counter()
    m.fit(X["fit"], Y["fit"], eval_set=[(X["es"], Y["es"])], eval_metric="quantile",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    t1 = time.perf_counter()
    pred = m.predict(X["val"])
    return pred, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1, "best_iteration": int(m.best_iteration_)}


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--houses", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    trials, seeds, max_epochs = (2, [0], 1) if args.smoke else (args.trials, SEEDS, MAX_EPOCHS)
    base = RESULTS / ("refit_smoke" if args.smoke else "refit")
    for house in args.houses:
        t0 = time.perf_counter()
        out = base / f"house{house}"; out.mkdir(parents=True, exist_ok=True)
        print(f"House {house}", flush=True)
        d = RefitDataset(house)
        stage2.STEP_FEATURES = d.step_features              # network input width = this house's channels
        (out / "audit.json").write_text(json.dumps(d.audit, indent=2, default=str))
        print("  audit:", json.dumps(d.audit["splits"], default=str), flush=True)
        tp = time.perf_counter(); best = tune(d, out, trials, max_epochs); t_tune = time.perf_counter() - tp
        tp = time.perf_counter(); test(d, out, best, seeds, max_epochs); t_test = time.perf_counter() - tp
        env = pipeline.environment()
        if DEV.type == "cuda":
            env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
        log_file = out / "run_log.json"
        log = json.loads(log_file.read_text()) if log_file.exists() else {"runs": []}
        log["runs"].append({"house": house, "trials": trials, "seeds": seeds, "max_epochs": max_epochs, "patience": PATIENCE,
                            "window": WINDOW, "horizons": HORIZONS, "sampler": f"TPE seed {SAMPLER_SEED}",
                            "device_neural": str(DEV), "device_trees": "CPU", "environment": env,
                            "optuna": optuna.__version__, "tune_s": round(t_tune, 1), "test_s": round(t_test, 1),
                            "total_s": round(time.perf_counter() - t0, 1)})
        log_file.write_text(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
