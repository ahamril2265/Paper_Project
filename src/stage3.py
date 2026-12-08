"""Stage 3: peak-aware training objectives for the best tree model (LightGBM) and the best neural model (GRU).

Hyperparameters are fixed at the Stage 2 optimum; only the training objective changes.
Peak hours for TRAINING losses are defined by the 75th percentile of the training targets
(no look at validation). Peak metrics use the 75th percentile of the evaluation set, as in Stages 1-2.

Variants (each run with seeds 0, 1, 2; scored on validation, next hour):
  MSE baseline | quantile tau in {0.5, 0.7, 0.9} |
  asymmetric: squared error x alpha when y >= P75_train and the model under-predicts, alpha in {2, 4, 8} |
  peak sample weighting: squared error x beta when y >= P75_train, beta in {2, 4, 8} |
  hybrid (LightGBM only): peak classifier + separate peak / non-peak regressors, mixed by P(peak).

Run from src/ with the GPU environment:  ../.venv-gpu/Scripts/python.exe stage3.py [--smoke]
"""

import argparse
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pipeline import CAL, RESULTS, Dataset, environment, metrics
from stage2 import WINDOW, build_net

OUT = RESULTS / "stage3"
S2 = RESULTS / "stage2"
SEEDS = [0, 1, 2]
TAUS, ALPHAS, BETAS = [0.5, 0.7, 0.9], [2, 4, 8], [2, 4, 8]
MAX_EPOCHS, PATIENCE = 60, 8
NCPU = os.cpu_count()
DEV = torch.device(os.environ.get("FORECAST_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

VARIANTS = ([("MSE", None)] + [("quantile", t) for t in TAUS] + [("asymmetric", a) for a in ALPHAS]
            + [("peak-weighted", b) for b in BETAS])


def label(kind, v):
    return {"MSE": "MSE (baseline)", "quantile": f"Quantile tau={v}", "asymmetric": f"Asymmetric alpha={v}",
            "peak-weighted": f"Peak-weighted beta={v}", "hybrid": "Hybrid classifier+regressors"}[kind]


# ================================================================ LightGBM
def lgb_base(seed):
    p = json.loads((S2 / "LightGBM.json").read_text())["best_params"]
    assert p.pop("representation") == "flat"
    return dict(p, n_estimators=3000, subsample_freq=1, random_state=seed, n_jobs=NCPU,
                deterministic=True, force_row_wise=True, verbose=-1)


def asym_obj(thr, alpha):
    def f(y, p):
        w = np.where((y >= thr) & (p < y), alpha, 1.0)
        return w * (p - y), w
    return f


def asym_metric(thr, alpha):
    def f(y, p):
        w = np.where((y >= thr) & (p < y), alpha, 1.0)
        return "asym_mse", float(np.mean(w * (p - y) ** 2)), False
    return f


def fit_lgb(kind, v, seed, X, y, thr):
    """y dict of fit/es targets. thr is the train-P75 threshold in kW."""
    es = [lgb.early_stopping(100, verbose=False)]
    params = lgb_base(seed)
    t0 = time.perf_counter()
    if kind == "hybrid":
        cls = lgb.LGBMClassifier(**params)
        cls.fit(X["fit"], y["fit"] >= thr, eval_set=[(X["es"], y["es"] >= thr)], callbacks=es)
        regs = {}
        for name, mf, me in [("peak", y["fit"] >= thr, y["es"] >= thr), ("normal", y["fit"] < thr, y["es"] < thr)]:
            regs[name] = lgb.LGBMRegressor(**params).fit(X["fit"][mf], y["fit"][mf],
                                                         eval_set=[(X["es"][me], y["es"][me])], callbacks=es)
        t1 = time.perf_counter()
        pp = cls.predict_proba(X["val"])[:, 1]
        pred = pp * regs["peak"].predict(X["val"]) + (1 - pp) * regs["normal"].predict(X["val"])
        return pred, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1}
    fit_kw = {}
    if kind == "MSE":
        m = lgb.LGBMRegressor(**params)
    elif kind == "quantile":
        m = lgb.LGBMRegressor(**params, objective="quantile", alpha=v)
    elif kind == "peak-weighted":
        m = lgb.LGBMRegressor(**params)
        fit_kw = dict(sample_weight=np.where(y["fit"] >= thr, v, 1.0),
                      eval_sample_weight=[np.where(y["es"] >= thr, v, 1.0)])
    elif kind == "asymmetric":   # custom objective starts at 0, so centre the target
        mu = float(np.mean(y["fit"]))
        m = lgb.LGBMRegressor(**params, objective=asym_obj(thr - mu, v))
        m.fit(X["fit"], y["fit"] - mu, eval_set=[(X["es"], y["es"] - mu)],
              eval_metric=asym_metric(thr - mu, v), callbacks=es)
        t1 = time.perf_counter()
        pred = m.predict(X["val"]) + mu
        return pred, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1, "best_iteration": int(m.best_iteration_)}
    m.fit(X["fit"], y["fit"], eval_set=[(X["es"], y["es"])], callbacks=es, **fit_kw)
    t1 = time.perf_counter()
    pred = m.predict(X["val"])
    return pred, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1, "best_iteration": int(m.best_iteration_)}


# ================================================================ GRU (GPU)
class GpuSeq:
    def __init__(self, d):
        self.d = d
        self.F = torch.from_numpy(d.scaled_steps()).to(DEV)
        self.offs = torch.arange(-WINDOW + 1, 1, device=DEV)
        self.ys = torch.from_numpy(d.scaled_target(d.y).astype(np.float32)).to(DEV)
        self.cal = torch.from_numpy(d.frame[CAL].to_numpy(np.float32)).to(DEV)

    def batch(self, j):
        return self.F[(j - 1)[:, None] + self.offs[None, :]], self.cal[j], self.ys[j]


def make_loss(kind, v, thr_s):
    if kind == "MSE":
        return lambda p, y: torch.mean((p - y) ** 2)
    if kind == "quantile":
        return lambda p, y: torch.mean(torch.maximum(v * (y - p), (v - 1) * (y - p)))
    if kind == "asymmetric":
        return lambda p, y: torch.mean(torch.where((y >= thr_s) & (p < y), float(v), 1.0) * (p - y) ** 2)
    if kind == "peak-weighted":
        return lambda p, y: torch.mean(torch.where(y >= thr_s, float(v), 1.0) * (p - y) ** 2)
    raise ValueError(kind)


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def fit_gru(kind, v, seed, S, J, thr_s, hp, max_epochs):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rng = np.random.default_rng(seed)
    model = build_net("GRU", hp).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loss_fn = make_loss(kind, v, thr_s)
    jfit = torch.as_tensor(J["fit"], device=DEV)
    Xe, Se, ye = S.batch(torch.as_tensor(J["es"], device=DEV))
    best, best_state, wait, epochs = float("inf"), None, PATIENCE, 0
    sync()
    t0 = time.perf_counter()
    for epoch in range(max_epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(jfit)), device=DEV)
        for k in range(0, len(perm), hp["batch"]):
            x, s, y = S.batch(jfit[perm[k:k + hp["batch"]]])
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
    with torch.no_grad():
        x, s, _ = S.batch(torch.as_tensor(J["val"], device=DEV))
        pred = S.d.unscale_target(model(x, s).cpu().numpy())
    sync()
    return pred, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1, "epochs": epochs}


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 seed, 2 GRU epochs, separate output folder")
    args = ap.parse_args()
    out = OUT.parent / "stage3_smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    seeds = [0] if args.smoke else SEEDS
    max_epochs = 2 if args.smoke else MAX_EPOCHS
    t_start = time.perf_counter()

    d = Dataset()
    J = {"fit": d.targets("train", inner="fit"), "es": d.targets("train", inner="es"), "val": d.targets("val")}
    yval = d.y[J["val"]]
    thr = float(np.percentile(d.y[d.targets("train")], 75))
    thr_s = float(d.scaled_target(thr))
    X = {k: d.flat_window(j, WINDOW) for k, j in J.items()}
    Y = {k: d.y[j] for k, j in J.items()}
    S = GpuSeq(d)
    gru_hp = json.loads((S2 / "GRU.json").read_text())["best_params"]

    res_file, pred_file = out / "variants.json", out / "val_predictions.csv"
    results = json.loads(res_file.read_text()) if res_file.exists() else []
    preds = pd.read_csv(pred_file, index_col=0).to_dict("list") if pred_file.exists() else {}
    done = {(r["model"], r["variant"]) for r in results}

    jobs = [("LightGBM", k, v) for k, v in VARIANTS + [("hybrid", None)]] + [("GRU", k, v) for k, v in VARIANTS]
    for model, kind, v in jobs:
        name = label(kind, v)
        if (model, name) in done:
            continue
        runs, ps = [], []
        for seed in seeds:
            if model == "LightGBM":
                p, info = fit_lgb(kind, v, seed, X, Y, thr)
            else:
                p, info = fit_gru(kind, v, seed, S, J, thr_s, gru_hp, max_epochs)
            runs.append({"seed": seed, **metrics(yval, p), **info})
            ps.append(p)
        results.append({"model": model, "variant": name, "kind": kind, "param": v, "runs": runs})
        preds[f"{model} | {name}"] = list(np.mean(ps, axis=0))
        res_file.write_text(json.dumps(results, indent=2))
        pd.DataFrame(preds, index=d.index[J["val"]]).to_csv(pred_file)
        print(model, name, "MAE", round(np.mean([r["MAE"] for r in runs]), 4),
              "peak_bias", round(np.mean([r["peak_bias"] for r in runs]), 4), flush=True)

    env = environment()
    if DEV.type == "cuda":
        env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    log = {"environment": env, "device_neural": str(DEV), "device_trees": "CPU",
           "train_peak_threshold_kW": thr, "seeds": seeds, "taus": TAUS, "alphas": ALPHAS, "betas": BETAS,
           "lightgbm_params": "Stage 2 best (results/stage2/LightGBM.json), flattened 24h window",
           "gru_params": gru_hp, "max_epochs": max_epochs, "patience": PATIENCE,
           "early_stopping": "same loss as training objective, on last 15% of train targets",
           "timing_method": "time.perf_counter wall clock; torch.cuda.synchronize before each reading",
           "this_run_s": round(time.perf_counter() - t_start, 1)}
    (out / "run_log.json").write_text(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
