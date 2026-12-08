"""Stage 4: final evaluation.

Parts (run any subset with --parts):
  test     Test-split evaluation at horizons 1, 3, 6, 24 h (direct models, one model per horizon).
           Models are refitted on train+val (first 85% fit, last 15% early stopping) with the
           Stage 2 hyperparameters (tuned at h=1) and Stage 3 peak-aware variants; seeds 0, 1, 2.
           Writes per-seed metrics, test predictions, DM tests (best model vs every other model,
           absolute-error loss, Harvey-Leybourne-Newbold correction, HAC lag h-1, each seed),
           and a load-regime breakdown for all models.
  rolling  Rolling-origin (expanding window) evaluation by calendar quarter, h = 1, seed 0.
           Each fold trains on all data before the quarter; scaler fitted on that data only.
  scaling  Data scaling: the most recent 25/50/75/100% of train+val targets; LightGBM vs LSTM vs
           Transformer; tested on the test split, h = 1, seeds 0, 1, 2.
  resolution  15-min, 30-min and hourly data; naive vs LightGBM vs GRU; one step ahead with a
           24-hour input window; tested on the test split; seeds 0, 1, 2.

Trees run on CPU; neural models on the GPU if available.
Run from src/:  ../.venv-gpu/Scripts/python.exe stage4.py --parts test rolling scaling resolution [--smoke]
"""

import argparse
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from scipy import stats

from pipeline import CAL, RESULTS, Dataset, environment, metrics
from stage2 import NEURAL, TREES, build_net, fit_tree, space
from stage3 import DEV, fit_lgb, make_loss, sync

import optuna

OUT = RESULTS / "stage4"
S2 = RESULTS / "stage2"
HORIZONS = [1, 3, 6, 24]
SEEDS = [0, 1, 2]
WINDOW_HOURS = 24
MAX_EPOCHS, PATIENCE = 60, 8
PEAK_VARIANTS = [("quantile", 0.5), ("asymmetric", 2), ("asymmetric", 4), ("peak-weighted", 4)]
VLABEL = {"quantile": "quantile tau={}", "asymmetric": "asymmetric alpha={}", "peak-weighted": "peak-weighted beta={}"}
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def best_params(name):
    fn = name.replace(" ", "_").replace("(", "").replace(")", "")
    return json.loads((S2 / f"{fn}.json").read_text())["best_params"]


def inner_split(j, frac=0.15):
    cut = int(len(j) * (1 - frac))
    return j[:cut], j[cut:]


# ================================================================ sequence data (any device, any scaler)
class Seq:
    def __init__(self, d, scale_end, window, scale_start=0):
        fr = d.frame
        ref = fr.iloc[scale_start:scale_end]
        mean, std = ref.mean(), ref.std().replace(0, 1.0)
        self.m, self.s = float(mean.iloc[0]), float(std.iloc[0])     # target is the first column
        assert fr.columns[0] == "Global_active_power"
        self.F = torch.from_numpy(((fr - mean) / std).to_numpy(np.float32)).to(DEV)
        self.ys = torch.from_numpy(((d.y - self.m) / self.s).astype(np.float32)).to(DEV)
        self.cal = torch.from_numpy(fr[CAL].to_numpy(np.float32)).to(DEV)
        self.offs = torch.arange(-window + 1, 1, device=DEV)
        self.window = window

    def batch(self, j, h):
        return self.F[(j - h)[:, None] + self.offs[None, :]], self.cal[j], self.ys[j]


def fit_seq(name, hp, seed, S, jfit, jes, jev, h, kind="MSE", v=None, thr=None, max_epochs=MAX_EPOCHS,
            return_model=False):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rng = np.random.default_rng(seed)
    import stage2
    stage2.WINDOW = S.window                      # PatchTransformer reads the window length
    model = build_net(name, hp).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loss_fn = make_loss(kind, v, None if thr is None else (thr - S.m) / S.s)
    jf = torch.as_tensor(jfit, device=DEV)
    Xe, Se, ye = S.batch(torch.as_tensor(jes, device=DEV), h)
    best, best_state, wait, epochs = float("inf"), None, PATIENCE, 0
    sync()
    t0 = time.perf_counter()
    for epoch in range(max_epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(jf)), device=DEV)
        for k in range(0, len(perm), hp["batch"]):
            x, s, y = S.batch(jf[perm[k:k + hp["batch"]]], h)
            opt.zero_grad()
            loss_fn(model(x, s), y).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xe, Se), ye).item()
        epochs = epoch + 1
        if val < best - 1e-6:
            best, best_state, wait = val, {k: t.clone() for k, t in model.state_dict().items()}, PATIENCE
        else:
            wait -= 1
            if wait == 0:
                break
    model.load_state_dict(best_state)
    sync()
    t1 = time.perf_counter()
    preds = []
    with torch.no_grad():
        je = torch.as_tensor(jev, device=DEV)
        for k in range(0, len(je), 8192):
            x, s, _ = S.batch(je[k:k + 8192], h)
            preds.append(model(x, s).cpu().numpy())
    sync()
    pred = np.concatenate(preds) * S.s + S.m
    info = {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1, "epochs": epochs}
    return (pred, info, model) if return_model else (pred, info)


# ================================================================ trees
def tree_inputs(d, rep, J, h, window):
    if rep == "flat":
        return {k: d.flat_window(j, window, h) for k, j in J.items()}
    return {k: d.lag_features(j, h).to_numpy() for k, j in J.items()}


def fit_tree_h(name, seed, d, J, h, window, cache):
    p = space(optuna.trial.FixedTrial(best_params(name)), name)
    rep = p["representation"]
    key = (rep, h)
    if key not in cache:
        cache[key] = tree_inputs(d, rep, J, h, window)
    X = {rep: {"fit": cache[key]["fit"], "es": cache[key]["es"], "val": cache[key]["ev"]},
         "j": {"fit": J["fit"], "es": J["es"]}}
    return fit_tree(name, p, seed, X, d)


def fit_lgb_variant(kind, v, seed, d, J, h, window, cache, thr):
    key = ("flat", h)
    if key not in cache:
        cache[key] = tree_inputs(d, "flat", J, h, window)
    X = {"fit": cache[key]["fit"], "es": cache[key]["es"], "val": cache[key]["ev"]}
    Y = {"fit": d.y[J["fit"]], "es": d.y[J["es"]]}
    return fit_lgb(kind, v, seed, X, Y, thr)


def naive(d, jev, h, kind):
    return d.y[jev - h] if kind == "naive" else d.y[jev - 24 * d.sph * int(np.ceil(h / (24 * d.sph)))]


# ================================================================ Diebold-Mariano
def dm_test(y, p1, p2, h):
    """H0: equal expected absolute error. Negative statistic -> model 1 more accurate."""
    dlt = np.abs(y - p1) - np.abs(y - p2)
    n, mu = len(dlt), dlt.mean()
    dc = dlt - mu
    gamma = [np.dot(dc[k:], dc[:n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        var = gamma[0] / n
    stat = mu / np.sqrt(var)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)          # HLN small-sample correction
    pval = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(pval)


def regimes(y, p, ref):
    q25, q75 = np.percentile(ref, [25, 75])
    out = {}
    for name, m in [("low (<P25)", y < q25), ("mid (P25-P75)", (y >= q25) & (y < q75)), ("peak (>=P75)", y >= q75)]:
        e = p[m] - y[m]
        out[name] = {"MAE": float(np.mean(np.abs(e))), "bias": float(np.mean(e)), "n": int(m.sum())}
    return out


# ================================================================ parts
def part_test(d, out, seeds, max_epochs, horizons):
    res_file = out / "test_metrics.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else []
    done = {(r["horizon"], r["model"]) for r in results}
    jtrv = np.concatenate([d.targets("train"), d.targets("val")])
    scale_end = d.bounds["val"][1]
    window = WINDOW_HOURS * d.sph
    S = Seq(d, scale_end, window)
    for h in horizons:
        jall = np.concatenate([d.targets("train", h), d.targets("val", h)])
        jfit, jes = inner_split(jall)
        jev = d.targets("test", h)
        J = {"fit": jfit, "es": jes, "ev": jev}
        y = d.y[jev]
        thr = float(np.percentile(d.y[jall], 75))
        cache = {}
        pred_file = out / f"test_predictions_h{h}.csv"
        preds = pd.read_csv(pred_file, index_col=0).to_dict("list") if pred_file.exists() else {}
        jobs = [("Naive", None), ("Seasonal naive", None)] + [(m, None) for m in TREES + NEURAL]
        jobs += [(f"LightGBM {VLABEL[k].format(v)}", (k, v)) for k, v in PEAK_VARIANTS]
        jobs += [(f"GRU {VLABEL[k].format(v)}", (k, v)) for k, v in PEAK_VARIANTS]
        for name, var in jobs:
            if (h, name) in done:
                continue
            runs = []
            if name in ("Naive", "Seasonal naive"):
                p = naive(d, jev, h, "naive" if name == "Naive" else "seasonal")
                runs.append({"seed": None, **metrics(y, p)})
                preds[f"{name} | s0"] = list(p)
            else:
                for seed in seeds:
                    if var is None and name in TREES:
                        p, info = fit_tree_h(name, seed, d, J, h, window, cache)
                    elif var is None:
                        p, info = fit_seq(name, best_params(name), seed, S, jfit, jes, jev, h, max_epochs=max_epochs)
                    elif name.startswith("LightGBM"):
                        p, info = fit_lgb_variant(var[0], var[1], seed, d, J, h, window, cache, thr)
                    else:
                        p, info = fit_seq("GRU", best_params("GRU"), seed, S, jfit, jes, jev, h, var[0], var[1],
                                          thr, max_epochs=max_epochs)
                    runs.append({"seed": seed, **metrics(y, p), **info})
                    preds[f"{name} | s{seed}"] = list(p)
            results.append({"horizon": h, "model": name, "runs": runs,
                            "regimes": [regimes(y, np.asarray(preds[f"{name} | s{r['seed'] or 0}"]), y) for r in runs]})
            res_file.write_text(json.dumps(results, indent=2))
            pd.DataFrame(preds, index=d.index[jev]).to_csv(pred_file)
            print("test h", h, name, "MAE", round(np.mean([r["MAE"] for r in runs]), 4), flush=True)
        # DM tests: best (lowest mean MAE) vs every other model, each seed
        hr = [r for r in results if r["horizon"] == h]
        mean_mae = {r["model"]: np.mean([x["MAE"] for x in r["runs"]]) for r in hr}
        best = min(mean_mae, key=mean_mae.get)
        dm = []
        for r in hr:
            if r["model"] == best:
                continue
            for s in seeds:
                pb = np.asarray(preds.get(f"{best} | s{s}", preds.get(f"{best} | s0")))
                po = np.asarray(preds.get(f"{r['model']} | s{s}", preds.get(f"{r['model']} | s0")))
                stat, pv = dm_test(y, pb, po, h)
                dm.append({"best": best, "other": r["model"], "seed": s, "DM": stat, "p": pv})
        (out / f"dm_h{h}.json").write_text(json.dumps(dm, indent=2))
    meta = {"fit_data": "train+val targets, first 85% fit / last 15% early stopping",
            "scaler": "fitted on train+val rows", "test_targets": {h: int(len(d.targets("test", h))) for h in horizons},
            "hyperparameters": "Stage 2 best (tuned at h=1) reused for every horizon",
            "peak_threshold_training": "P75 of train+val targets for each horizon",
            "dm": "absolute-error loss, HAC variance with lag h-1, HLN correction, t(n-1), two-sided; per seed"}
    (out / "test_meta.json").write_text(json.dumps(meta, indent=2, default=str))


def quarter_folds(d):
    idx = d.index
    q = pd.period_range("2008Q1", idx[-1].to_period("Q"), freq="Q")
    folds = []
    for per in q:
        s = int(np.searchsorted(idx, per.start_time))
        e = int(np.searchsorted(idx, per.end_time, side="right"))
        folds.append((str(per), s, e))
    return folds


def part_rolling(d, out, max_epochs):
    res_file = out / "rolling_origin.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else []
    done = {(r["fold"], r["model"]) for r in results}
    window = WINDOW_HOURS * d.sph
    allj = np.arange(d.max_hist, len(d.y))
    allj = allj[~d.missing[allj]]
    for fold, s, e in quarter_folds(d):
        jtr = allj[allj < s]
        jfit, jes = inner_split(jtr)
        jev = allj[(allj >= s) & (allj < e)]
        J = {"fit": jfit, "es": jes, "ev": jev}
        y = d.y[jev]
        S = Seq(d, s, window)
        cache = {}
        for name in ["Naive", "Seasonal naive"] + TREES + NEURAL:
            if (fold, name) in done:
                continue
            if name in ("Naive", "Seasonal naive"):
                p, info = naive(d, jev, 1, "naive" if name == "Naive" else "seasonal"), {}
            elif name in TREES:
                p, info = fit_tree_h(name, 0, d, J, 1, window, cache)
            else:
                p, info = fit_seq(name, best_params(name), 0, S, jfit, jes, jev, 1, max_epochs=max_epochs)
            results.append({"fold": fold, "start": str(d.index[s]), "end": str(d.index[e - 1]),
                            "n_train": int(len(jtr)), "model": name, **metrics(y, p),
                            **{k: v for k, v in info.items() if k.endswith("_s")}})
            res_file.write_text(json.dumps(results, indent=2))
            print("rolling", fold, name, round(results[-1]["MAE"], 4), flush=True)


def part_scaling(d, out, seeds, max_epochs):
    res_file = out / "data_scaling.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else []
    done = {(r["fraction"], r["model"]) for r in results}
    window = WINDOW_HOURS * d.sph
    jall = np.concatenate([d.targets("train"), d.targets("val")])
    jev = d.targets("test")
    y = d.y[jev]
    for frac in [0.25, 0.5, 0.75, 1.0]:
        jsub = jall[int(len(jall) * (1 - frac)):]
        jfit, jes = inner_split(jsub)
        J = {"fit": jfit, "es": jes, "ev": jev}
        first_row = int(jsub[0]) - d.max_hist
        S = Seq(d, d.bounds["val"][1], window, scale_start=max(first_row, 0))   # scaler on the rows used
        cache = {}
        for name in ["LightGBM", "LSTM", "PatchTST-style Transformer"]:
            if (frac, name) in done:
                continue
            runs = []
            for seed in seeds:
                if name == "LightGBM":
                    p, info = fit_tree_h(name, seed, d, J, 1, window, cache)
                else:
                    p, info = fit_seq(name, best_params(name), seed, S, jfit, jes, jev, 1, max_epochs=max_epochs)
                runs.append({"seed": seed, **metrics(y, p), **info})
            results.append({"fraction": frac, "n_train_targets": int(len(jsub)),
                            "first_target": str(d.index[jsub[0]]), "model": name, "runs": runs})
            res_file.write_text(json.dumps(results, indent=2))
            print("scaling", frac, name, round(np.mean([r["MAE"] for r in runs]), 4), flush=True)


def part_resolution(out, seeds, max_epochs, d_hourly=None):
    res_file = out / "resolution.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else []
    done = {(r["freq"], r["model"]) for r in results}
    for freq in ["15min", "30min", "1h"]:
        if all((freq, m) in done for m in ["Naive", "LightGBM", "GRU"]):
            continue
        d = d_hourly if (freq == "1h" and d_hourly is not None) else Dataset(freq=freq)
        window = WINDOW_HOURS * d.sph
        jall = np.concatenate([d.targets("train"), d.targets("val")])
        jfit, jes = inner_split(jall)
        jev = d.targets("test")
        J = {"fit": jfit, "es": jes, "ev": jev}
        y = d.y[jev]
        S = Seq(d, d.bounds["val"][1], window)
        cache = {}
        for name in ["Naive", "LightGBM", "GRU"]:
            if (freq, name) in done:
                continue
            runs = []
            if name == "Naive":
                runs.append({"seed": None, **metrics(y, d.y[jev - 1])})
            for seed in ([] if name == "Naive" else seeds):
                if name == "LightGBM":
                    p, info = fit_tree_h(name, seed, d, J, 1, window, cache)
                else:
                    p, info = fit_seq(name, best_params(name), seed, S, jfit, jes, jev, 1, max_epochs=max_epochs)
                runs.append({"seed": seed, **metrics(y, p), **info})
            results.append({"freq": freq, "window_steps": window, "model": name, "n_test": int(len(jev)),
                            "audit": d.audit["hourly"], "runs": runs})
            res_file.write_text(json.dumps(results, indent=2))
            print("resolution", freq, name, round(np.mean([r["MAE"] for r in runs]), 4), flush=True)
        del d, S, cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["test", "rolling", "scaling", "resolution"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = RESULTS / ("stage4_smoke" if args.smoke else "stage4")
    out.mkdir(parents=True, exist_ok=True)
    seeds = [0] if args.smoke else SEEDS
    max_epochs = 1 if args.smoke else MAX_EPOCHS
    t0 = time.perf_counter()
    timings = {}
    d = Dataset()
    for part in args.parts:
        tp = time.perf_counter()
        if part == "test":
            part_test(d, out, seeds, max_epochs, [1, 24] if args.smoke else HORIZONS)
        elif part == "rolling":
            part_rolling(d, out, max_epochs)
        elif part == "scaling":
            part_scaling(d, out, seeds, max_epochs)
        elif part == "resolution":
            part_resolution(out, seeds, max_epochs, d)
        timings[part] = round(time.perf_counter() - tp, 1)
    env = environment()
    if DEV.type == "cuda":
        env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    log_file = out / "run_log.json"
    log = json.loads(log_file.read_text()) if log_file.exists() else {"runs": []}
    log["runs"].append({"parts": args.parts, "part_seconds": timings, "environment": env,
                        "device_neural": str(DEV), "device_trees": "CPU", "seeds": seeds, "max_epochs": max_epochs,
                        "patience": PATIENCE, "window_hours": WINDOW_HOURS,
                        "timing_method": "time.perf_counter wall clock; torch.cuda.synchronize around GPU timing",
                        "total_s": round(time.perf_counter() - t0, 1)})
    log_file.write_text(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
