"""Stage 2: equal-budget Optuna tuning of all models on the validation split (next-hour horizon).

Every tuned model gets the same number of TPE trials (default 50, sampler seed 0) and the same
objective: validation MAE. Fitting uses the first 85% of train targets; early stopping uses the
last 15% of train targets. The test split is not touched.

After tuning, each model is refitted with its best hyperparameters under seeds 0, 1, 2 and
scored on validation (mean +/- SD). Results are written per model, so the script can resume.

Run from src/:  ../.venv/Scripts/python.exe stage2.py [--trials 50] [--models LightGBM GRU ...]
"""

import argparse
import json
import math
import os
import time

import catboost as cb
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from pipeline import CAL, RESULTS, STEP_FEATURES, Dataset, environment, metrics

WINDOW = 24                      # chosen in Stage 1
FINAL_SEEDS = [0, 1, 2]
SAMPLER_SEED = 0
NCPU = os.cpu_count()
MAX_EPOCHS, PATIENCE = 60, 8
torch.set_num_threads(NCPU)
optuna.logging.set_verbosity(optuna.logging.WARNING)

TREES = ["Random forest", "LightGBM", "XGBoost", "CatBoost"]
NEURAL = ["GRU", "LSTM", "TCN", "PatchTST-style Transformer"]
BASELINES = ["Naive (t-1)", "Seasonal naive (t-24)"]


# ================================================================ search spaces
def space(trial, name):
    s = trial.suggest_float, trial.suggest_int, trial.suggest_categorical
    f, i, c = s
    if name == "Random forest":
        return dict(representation=c("representation", ["flat", "lag"]), n_estimators=i("n_estimators", 100, 500, step=50),
                    max_depth=c("max_depth", [8, 12, 16, 24, None]), min_samples_leaf=i("min_samples_leaf", 1, 20),
                    max_features=c("max_features", ["sqrt", 0.3, 0.5, 1.0]))
    if name == "LightGBM":
        return dict(representation=c("representation", ["flat", "lag"]), learning_rate=f("learning_rate", 0.01, 0.2, log=True),
                    num_leaves=i("num_leaves", 15, 255, log=True), min_child_samples=i("min_child_samples", 5, 100, log=True),
                    subsample=f("subsample", 0.5, 1.0), colsample_bytree=f("colsample_bytree", 0.3, 1.0),
                    reg_lambda=f("reg_lambda", 1e-3, 10, log=True))
    if name == "XGBoost":
        return dict(representation=c("representation", ["flat", "lag"]), learning_rate=f("learning_rate", 0.01, 0.2, log=True),
                    max_depth=i("max_depth", 3, 10), min_child_weight=f("min_child_weight", 1, 20, log=True),
                    subsample=f("subsample", 0.5, 1.0), colsample_bytree=f("colsample_bytree", 0.3, 1.0),
                    reg_lambda=f("reg_lambda", 1e-3, 10, log=True))
    if name == "CatBoost":
        return dict(representation=c("representation", ["flat", "lag"]), learning_rate=f("learning_rate", 0.01, 0.2, log=True),
                    depth=i("depth", 4, 10), l2_leaf_reg=f("l2_leaf_reg", 1, 30, log=True),
                    rsm=f("rsm", 0.3, 1.0))
    common = dict(lr=f("lr", 1e-4, 3e-3, log=True), batch=c("batch", [64, 128, 256]), dropout=f("dropout", 0.0, 0.4),
                  weight_decay=f("weight_decay", 1e-6, 1e-3, log=True))
    if name in ("GRU", "LSTM"):
        return dict(common, hidden=c("hidden", [32, 64, 128]), layers=i("layers", 1, 3))
    if name == "TCN":
        return dict(common, channels=c("channels", [16, 32, 64]), kernel=c("kernel", [2, 3]), blocks=i("blocks", 2, 5))
    if name == "PatchTST-style Transformer":
        return dict(common, patch=c("patch", [3, 4, 6, 8]), d_model=c("d_model", [32, 64]), heads=c("heads", [2, 4]),
                    enc_layers=i("enc_layers", 1, 3), ff=c("ff", [64, 128]))
    raise ValueError(name)


SPACE_TEXT = {
    "Random forest": "representation {flat, lag}; n_estimators 100-500 step 50; max_depth {8,12,16,24,None}; min_samples_leaf 1-20; max_features {sqrt,0.3,0.5,1.0}",
    "LightGBM": "representation {flat, lag}; learning_rate 0.01-0.2 (log); num_leaves 15-255 (log); min_child_samples 5-100 (log); subsample 0.5-1; colsample_bytree 0.3-1; reg_lambda 1e-3-10 (log); n_estimators up to 3000 with early stopping (100)",
    "XGBoost": "representation {flat, lag}; learning_rate 0.01-0.2 (log); max_depth 3-10; min_child_weight 1-20 (log); subsample 0.5-1; colsample_bytree 0.3-1; reg_lambda 1e-3-10 (log); n_estimators up to 3000 with early stopping (100)",
    "CatBoost": "representation {flat, lag}; learning_rate 0.01-0.2 (log); depth 4-10; l2_leaf_reg 1-30 (log); rsm 0.3-1; iterations up to 3000 with early stopping (100)",
    "GRU": "lr 1e-4-3e-3 (log); batch {64,128,256}; dropout 0-0.4; weight_decay 1e-6-1e-3 (log); hidden {32,64,128}; layers 1-3",
    "LSTM": "lr 1e-4-3e-3 (log); batch {64,128,256}; dropout 0-0.4; weight_decay 1e-6-1e-3 (log); hidden {32,64,128}; layers 1-3",
    "TCN": "lr 1e-4-3e-3 (log); batch {64,128,256}; dropout 0-0.4; weight_decay 1e-6-1e-3 (log); channels {16,32,64}; kernel {2,3}; residual blocks 2-5 (dilation 2^k)",
    "PatchTST-style Transformer": "lr 1e-4-3e-3 (log); batch {64,128,256}; dropout 0-0.4; weight_decay 1e-6-1e-3 (log); patch length {3,4,6,8}; d_model {32,64}; heads {2,4}; encoder layers 1-3; feed-forward {64,128}",
}


# ================================================================ tree models
def fit_tree(name, p, seed, X, d):
    rep = p["representation"]
    Xf, Xe, Xv = X[rep]["fit"], X[rep]["es"], X[rep]["val"]
    yf, ye = d.y[X["j"]["fit"]], d.y[X["j"]["es"]]
    hp = {k: v for k, v in p.items() if k != "representation"}
    t0 = time.perf_counter()
    info = {}
    if name == "Random forest":
        m = RandomForestRegressor(**hp, random_state=seed, n_jobs=NCPU).fit(Xf, yf)
    elif name == "LightGBM":
        m = lgb.LGBMRegressor(**hp, n_estimators=3000, subsample_freq=1, random_state=seed, n_jobs=NCPU,
                              deterministic=True, force_row_wise=True, verbose=-1)
        m.fit(Xf, yf, eval_set=[(Xe, ye)], callbacks=[lgb.early_stopping(100, verbose=False)])
        info["best_iteration"] = int(m.best_iteration_)
    elif name == "XGBoost":
        m = xgb.XGBRegressor(**hp, n_estimators=3000, tree_method="hist", early_stopping_rounds=100,
                             random_state=seed, n_jobs=NCPU)
        m.fit(Xf, yf, eval_set=[(Xe, ye)], verbose=False)
        info["best_iteration"] = int(m.best_iteration)
    elif name == "CatBoost":
        m = cb.CatBoostRegressor(**hp, iterations=3000, od_type="Iter", od_wait=100, random_seed=seed,
                                 thread_count=NCPU, verbose=False, allow_writing_files=False)
        m.fit(Xf, yf, eval_set=(Xe, ye), use_best_model=True)
        info["best_iteration"] = int(m.get_best_iteration())
    t1 = time.perf_counter()
    pred = m.predict(Xv)
    info.update(train_s=t1 - t0, infer_s=time.perf_counter() - t1)
    return pred, info


# ================================================================ neural models
class Recurrent(nn.Module):
    def __init__(self, cell, n_feat, n_static, hidden, layers, dropout):
        super().__init__()
        rnn = nn.GRU if cell == "GRU" else nn.LSTM
        self.rnn = rnn(n_feat, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, s):
        o, _ = self.rnn(x)
        return self.head(torch.cat([self.drop(o[:, -1]), s], 1)).squeeze(-1)


class TCNBlock(nn.Module):
    def __init__(self, cin, cout, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.c1 = nn.Conv1d(cin, cout, kernel, dilation=dilation)
        self.c2 = nn.Conv1d(cout, cout, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):                      # causal: left padding only
        h = self.drop(torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        h = self.drop(torch.relu(self.c2(nn.functional.pad(h, (self.pad, 0)))))
        return torch.relu(h + self.res(x))


class TCN(nn.Module):
    def __init__(self, n_feat, n_static, channels, kernel, blocks, dropout):
        super().__init__()
        layers, cin = [], n_feat
        for k in range(blocks):
            layers.append(TCNBlock(cin, channels, kernel, 2 ** k, dropout))
            cin = channels
        self.net = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(channels + n_static, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, s):
        h = self.net(x.transpose(1, 2))[:, :, -1]
        return self.head(torch.cat([h, s], 1)).squeeze(-1)


class PatchTransformer(nn.Module):
    """Small PatchTST-style encoder: non-overlapping patches of all channels -> linear embedding ->
    learned positional embedding -> Transformer encoder -> flatten -> joined with target calendar."""

    def __init__(self, n_feat, n_static, window, patch, d_model, heads, enc_layers, ff, dropout):
        super().__init__()
        self.patch, self.n_patch = patch, math.ceil(window / patch)
        self.left_pad = self.n_patch * patch - window
        self.embed = nn.Linear(patch * n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patch, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, enc_layers)
        self.head = nn.Sequential(nn.Linear(self.n_patch * d_model + n_static, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, s):
        if self.left_pad:
            x = nn.functional.pad(x, (0, 0, self.left_pad, 0))
        b = x.shape[0]
        z = self.embed(x.reshape(b, self.n_patch, -1)) + self.pos
        z = self.enc(z).reshape(b, -1)
        return self.head(torch.cat([z, s], 1)).squeeze(-1)


def build_net(name, p):
    nf, ns = len(STEP_FEATURES), len(CAL)
    if name in ("GRU", "LSTM"):
        return Recurrent(name, nf, ns, p["hidden"], p["layers"], p["dropout"])
    if name == "TCN":
        return TCN(nf, ns, p["channels"], p["kernel"], p["blocks"], p["dropout"])
    return PatchTransformer(nf, ns, WINDOW, p["patch"], p["d_model"], p["heads"], p["enc_layers"], p["ff"], p["dropout"])


class SeqData:
    def __init__(self, d):
        self.d = d
        self.F = torch.from_numpy(d.scaled_steps())
        self.offs = torch.arange(-WINDOW + 1, 1)
        self.ys = torch.from_numpy(d.scaled_target(d.y).astype(np.float32))
        self.cal = torch.from_numpy(d.frame[CAL].to_numpy(np.float32))

    def batch(self, j):
        j = torch.as_tensor(j)
        return self.F[(j - 1)[:, None] + self.offs[None, :]], self.cal[j], self.ys[j]


def fit_net(name, p, seed, S, J, trial=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_net(name, p)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    loss_fn = nn.MSELoss()
    Xe, Se, ye = S.batch(J["es"])
    jfit = J["fit"]
    best, best_state, wait, epochs = float("inf"), None, PATIENCE, 0
    t0 = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = rng.permutation(len(jfit))
        for k in range(0, len(perm), p["batch"]):
            x, s, y = S.batch(jfit[perm[k:k + p["batch"]]])
            opt.zero_grad()
            loss_fn(model(x, s), y).backward()
            opt.step()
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
    t1 = time.perf_counter()
    with torch.no_grad():
        x, s, _ = S.batch(J["val"])
        pred = S.d.unscale_target(model(x, s).numpy())
    n_params = sum(t.numel() for t in model.parameters())
    return pred, {"train_s": t1 - t0, "infer_s": time.perf_counter() - t1, "epochs": epochs, "n_params": n_params}


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--models", nargs="*", default=BASELINES + TREES + NEURAL)
    ap.add_argument("--out", default="stage2")
    args = ap.parse_args()
    out = RESULTS / args.out
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    d = Dataset()
    J = {"fit": d.targets("train", inner="fit"), "es": d.targets("train", inner="es"), "val": d.targets("val")}
    yval = d.y[J["val"]]
    X = {"j": J,
         "flat": {k: d.flat_window(j, WINDOW) for k, j in J.items()},
         "lag": {k: d.lag_features(j).to_numpy() for k, j in J.items()}}
    S = SeqData(d)
    preds = {}
    pred_file = out / "val_predictions.csv"
    if pred_file.exists():
        preds = pd.read_csv(pred_file, index_col=0).to_dict("list")

    for name in args.models:
        res_file = out / f"{name.replace(' ', '_').replace('(', '').replace(')', '')}.json"
        if res_file.exists():
            print("skip (done):", name)
            continue
        t_model = time.perf_counter()
        result = {"model": name}
        if name in BASELINES:
            lag = 1 if name.startswith("Naive") else 24
            p = d.y[J["val"] - lag]
            result.update(final=[{"seed": None, **metrics(yval, p)}])
            preds[name] = list(p)
        else:
            is_tree = name in TREES
            study = optuna.create_study(
                direction="minimize", sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5) if not is_tree
                else optuna.pruners.NopPruner())

            def objective(trial):
                p = space(trial, name)
                pred, info = (fit_tree(name, p, 0, X, d) if is_tree else fit_net(name, p, 0, S, J, trial))
                for k, v in info.items():
                    trial.set_user_attr(k, v)
                return metrics(yval, pred)["MAE"]

            study.optimize(objective, n_trials=args.trials)
            best = dict(study.best_params)
            hist = study.trials_dataframe()
            hist.to_csv(out / f"trials_{res_file.stem}.csv", index=False)
            final, seed_preds = [], []
            for seed in FINAL_SEEDS:
                p_full = space(optuna.trial.FixedTrial(best), name)
                pred, info = (fit_tree(name, p_full, seed, X, d) if is_tree else fit_net(name, p_full, seed, S, J))
                final.append({"seed": seed, **metrics(yval, pred), **info})
                seed_preds.append(pred)
                print(name, final[-1])
            preds[name] = list(np.mean(seed_preds, axis=0))
            n_pruned = int((hist["state"] == "PRUNED").sum())
            result.update(search_space=SPACE_TEXT[name], n_trials=len(hist), n_pruned=n_pruned,
                          best_trial=study.best_trial.number, best_tuning_val_MAE=study.best_value,
                          best_params=best, final=final,
                          tuning_wall_s=float(hist["duration"].dt.total_seconds().sum()))
        result["model_wall_s"] = time.perf_counter() - t_model
        res_file.write_text(json.dumps(result, indent=2, default=str))
        pd.DataFrame(preds, index=d.index[J["val"]]).to_csv(pred_file)
        print("done:", name, round(result["model_wall_s"], 1), "s")

    log = {"environment": environment(), "optuna": optuna.__version__, "xgboost": xgb.__version__,
           "catboost": cb.__version__, "window": WINDOW, "trials_per_model": args.trials,
           "sampler": f"TPE seed {SAMPLER_SEED}", "pruner_neural": "MedianPruner(n_startup_trials=10, n_warmup_steps=5) on early-stopping loss",
           "objective": "validation MAE, next hour", "final_seeds": FINAL_SEEDS,
           "neural_training": {"optimizer": "AdamW", "loss": "MSE on train-scaled target", "max_epochs": MAX_EPOCHS, "patience": PATIENCE},
           "timing_method": "time.perf_counter wall clock; final metrics are 3 refits (seeds 0,1,2)",
           "this_run_s": round(time.perf_counter() - t_start, 1)}
    (out / "run_log.json").write_text(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
