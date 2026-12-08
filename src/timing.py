"""Stage 6: controlled timing protocol (answers reviewer D2).

Protocol (identical for every model):
  * task: next-hour forecast; fit on train+val targets (first 85% fit, last 15% early stopping),
    Stage 2 hyperparameters, as in Stage 4;
  * repeats: 3 independent fits (seeds 0, 1, 2); reported as mean +/- SD;
  * training time: wall clock (time.perf_counter) around the fit call only, including early stopping;
    feature construction is excluded and timed separately;
  * batch inference: wall clock to predict all test targets in one call;
  * single-sample latency: median of 200 one-sample predictions after 10 warm-up calls;
  * size: serialised model bytes (LightGBM/XGBoost/CatBoost native format, pickled random forest,
    torch state_dict) and trainable parameters for neural models;
  * threads: trees use all logical CPUs; torch on CPU uses torch.set_num_threads(all logical CPUs);
    GPU timings call torch.cuda.synchronize() before every clock reading.

Run once per device from src/ (trees are timed in the CPU pass only):
  set FORECAST_DEVICE=cpu  & ../.venv-gpu/Scripts/python.exe timing.py
  set FORECAST_DEVICE=cuda & ../.venv-gpu/Scripts/python.exe timing.py
"""

import io
import json
import os
import pickle
import tempfile
import time

import catboost as cb
import lightgbm as lgb
import numpy as np
import optuna
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from pipeline import RESULTS, Dataset, environment, metrics
from stage2 import NEURAL, TREES, space
from stage3 import DEV, sync
from stage4 import Seq, best_params, fit_seq, inner_split

OUT = RESULTS / "stage6"
SEEDS = [0, 1, 2]
WINDOW = 24
NCPU = os.cpu_count()
N_LAT, N_WARM = 200, 10
torch.set_num_threads(NCPU)


def clock():
    sync()
    return time.perf_counter()


def tree_model(name, p, seed):
    hp = {k: v for k, v in p.items() if k != "representation"}
    if name == "Random forest":
        return RandomForestRegressor(**hp, random_state=seed, n_jobs=NCPU)
    if name == "LightGBM":
        return lgb.LGBMRegressor(**hp, n_estimators=3000, subsample_freq=1, random_state=seed, n_jobs=NCPU,
                                 deterministic=True, force_row_wise=True, verbose=-1)
    if name == "XGBoost":
        return xgb.XGBRegressor(**hp, n_estimators=3000, tree_method="hist", early_stopping_rounds=100,
                                random_state=seed, n_jobs=NCPU)
    return cb.CatBoostRegressor(**hp, iterations=3000, od_type="Iter", od_wait=100, random_seed=seed,
                                thread_count=NCPU, verbose=False, allow_writing_files=False)


def tree_size(name, m):
    if name == "LightGBM":
        return len(m.booster_.model_to_string().encode())
    if name == "XGBoost":
        return len(m.get_booster().save_raw("ubj"))
    if name == "CatBoost":
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.cbm")
            m.save_model(path)
            return os.path.getsize(path)
    return len(pickle.dumps(m))


def time_trees(d, J, y):
    rows = []
    for name in TREES:
        p = space(optuna.trial.FixedTrial(best_params(name)), name)
        t0 = time.perf_counter()
        build = (lambda j: d.flat_window(j, WINDOW, 1)) if p["representation"] == "flat" else (lambda j: d.lag_features(j, 1).to_numpy())
        X = {k: build(j) for k, j in J.items()}
        feat_s = time.perf_counter() - t0
        for seed in SEEDS:
            m = tree_model(name, p, seed)
            t0 = time.perf_counter()
            if name == "Random forest":
                m.fit(X["fit"], d.y[J["fit"]])
            elif name == "LightGBM":
                m.fit(X["fit"], d.y[J["fit"]], eval_set=[(X["es"], d.y[J["es"]])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
            elif name == "XGBoost":
                m.fit(X["fit"], d.y[J["fit"]], eval_set=[(X["es"], d.y[J["es"]])], verbose=False)
            else:
                m.fit(X["fit"], d.y[J["fit"]], eval_set=(X["es"], d.y[J["es"]]), use_best_model=True)
            train_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = m.predict(X["ev"])
            batch_s = time.perf_counter() - t0
            one = X["ev"][:1]
            for _ in range(N_WARM):
                m.predict(one)
            lat = []
            for k in range(N_LAT):
                x1 = X["ev"][k:k + 1]
                t0 = time.perf_counter()
                m.predict(x1)
                lat.append(time.perf_counter() - t0)
            rows.append({"model": name, "device": "cpu", "seed": seed, "train_s": train_s, "batch_infer_s": batch_s,
                         "n_test": int(len(y)), "latency_ms_median": 1e3 * float(np.median(lat)),
                         "latency_ms_p95": 1e3 * float(np.percentile(lat, 95)), "feature_build_s": feat_s,
                         "model_bytes": tree_size(name, m), "n_features": int(X["fit"].shape[1]),
                         "MAE": metrics(y, pred)["MAE"]})
            print(rows[-1], flush=True)
    return rows


def time_neural(d, J, y):
    rows = []
    S = Seq(d, d.bounds["val"][1], WINDOW)
    jev_t = torch.as_tensor(J["ev"], device=DEV)
    for name in NEURAL:
        hp = best_params(name)
        for seed in SEEDS:
            t0 = clock()
            pred, info, model = fit_seq(name, hp, seed, S, J["fit"], J["es"], J["ev"], 1, return_model=True)
            total = clock() - t0
            model.eval()
            with torch.no_grad():
                x, s, _ = S.batch(jev_t, 1)
                for _ in range(N_WARM):
                    model(x[:1], s[:1])
                t0 = clock()
                model(x, s)
                batch_s = clock() - t0
                lat = []
                for k in range(N_LAT):
                    t0 = clock()
                    model(x[k:k + 1], s[k:k + 1])
                    lat.append(clock() - t0)
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            rows.append({"model": name, "device": DEV.type, "seed": seed, "train_s": info["train_s"],
                         "fit_call_s": total, "epochs": info["epochs"], "batch_infer_s": batch_s,
                         "n_test": int(len(y)), "latency_ms_median": 1e3 * float(np.median(lat)),
                         "latency_ms_p95": 1e3 * float(np.percentile(lat, 95)),
                         "model_bytes": buf.getbuffer().nbytes,
                         "n_params": int(sum(p.numel() for p in model.parameters())),
                         "MAE": metrics(y, pred)["MAE"]})
            print(rows[-1], flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    d = Dataset()
    jall = np.concatenate([d.targets("train"), d.targets("val")])
    jfit, jes = inner_split(jall)
    J = {"fit": jfit, "es": jes, "ev": d.targets("test")}
    y = d.y[J["ev"]]
    rows = (time_trees(d, J, y) if DEV.type == "cpu" else []) + time_neural(d, J, y)
    env = environment()
    env["torch_threads"] = torch.get_num_threads()
    if DEV.type == "cuda":
        env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   gpu_memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1))
    import catboost, sklearn
    env.update(xgboost=xgb.__version__, catboost=catboost.__version__, optuna=optuna.__version__, scikit_learn=sklearn.__version__)
    res = {"device": DEV.type, "environment": env, "protocol": __doc__, "rows": rows,
           "total_s": round(time.perf_counter() - t_start, 1)}
    (OUT / f"timing_{DEV.type}.json").write_text(json.dumps(res, indent=2, default=str))
    print("done", res["total_s"], flush=True)


if __name__ == "__main__":
    main()
