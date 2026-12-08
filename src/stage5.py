"""Stage 5: explainability and ablation (test split, next-hour horizon).

1. SHAP values for LightGBM (best tree model), computed exactly with LightGBM's built-in TreeSHAP
   (booster.predict(pred_contrib=True)) on every test sample; aggregated by input channel and by lag.
2. Permutation importance, model-agnostic, for the GRU (best neural model on validation, Stage 2) and,
   for direct comparison, for LightGBM. One feature group is shuffled across test samples
   (the whole 24-hour history of that channel, and its target-hour value for calendar groups);
   importance = increase in test MAE; 5 repeats per group.
3. Ablation: LightGBM and GRU retrained (seeds 0, 1, 2) with a feature group removed. A removed group is
   replaced by a constant before training, so it carries no information (equivalent to dropping it,
   while keeping the model architectures unchanged).

Models are fitted on train+val (first 85% fit, last 15% early stopping) with Stage 2 hyperparameters,
exactly as in Stage 4. Run from src/:  ../.venv-gpu/Scripts/python.exe stage5.py [--smoke]
"""

import argparse
import json
import time

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import CAL, ELEC, RESULTS, STEP_FEATURES, Dataset, environment, metrics
from stage3 import DEV
from stage4 import Seq, best_params, fit_seq, inner_split

OUT = RESULTS / "stage5"
FIG = RESULTS / "figures"
SEEDS = [0, 1, 2]
WINDOW = 24
N_REPEATS = 5
GROUPS = {
    "Global_active_power (target history)": ["Global_active_power"],
    "Global_reactive_power": ["Global_reactive_power"],
    "Voltage": ["Voltage"],
    "Global_intensity": ["Global_intensity"],
    "Sub_metering_1 (kitchen)": ["Sub_metering_1"],
    "Sub_metering_2 (laundry)": ["Sub_metering_2"],
    "Sub_metering_3 (water heater / AC)": ["Sub_metering_3"],
    "Hour of day": ["hour_sin", "hour_cos"],
    "Day of week": ["dow_sin", "dow_cos"],
    "Weekend": ["weekend"],
    "Month": ["month_sin", "month_cos"],
    "Holiday": ["holiday"],
}
ABLATIONS = {
    "None (full model)": [],
    "- Sub_metering_1 (kitchen)": ["Sub_metering_1"],
    "- Sub_metering_2 (laundry)": ["Sub_metering_2"],
    "- Sub_metering_3 (water heater / AC)": ["Sub_metering_3"],
    "- all sub-metering": ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"],
    "- other electrical (reactive, voltage, intensity)": ["Global_reactive_power", "Voltage", "Global_intensity"],
    "- added calendar (day of week, weekend, month, holiday)": ["dow_sin", "dow_cos", "weekend", "month_sin", "month_cos", "holiday"],
    "- all calendar (incl. hour of day)": CAL,
}


def lgb_params(seed):
    p = dict(best_params("LightGBM"))
    assert p.pop("representation") == "flat"
    return dict(p, n_estimators=3000, subsample_freq=1, random_state=seed, n_jobs=-1,
                deterministic=True, force_row_wise=True, verbose=-1)


def fit_lgb(d, J, seed):
    X = {k: d.flat_window(j, WINDOW, 1) for k, j in J.items()}
    m = lgb.LGBMRegressor(**lgb_params(seed))
    t0 = time.perf_counter()
    m.fit(X["fit"], d.y[J["fit"]], eval_set=[(X["es"], d.y[J["es"]])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m, X, time.perf_counter() - t0


def flat_column_groups(names):
    """Map each flattened column to its channel and lag (target-hour calendar columns -> lag 'target')."""
    ch, lag = [], []
    for n in names:
        if n.startswith("target_"):
            ch.append(n[len("target_"):]); lag.append("target hour")
        else:
            c, l = n.rsplit("_t-", 1)
            ch.append(c); lag.append(int(l))
    return np.array(ch), np.array(lag, dtype=object)


def group_of(channel):
    for g, cols in GROUPS.items():
        if channel in cols:
            return g
    raise KeyError(channel)


# ---------------------------------------------------------------- permutation importance
def permutation_importance(predict, X, S, y, cols_idx, rng):
    """X: (n, window, n_feat) history; S: (n, n_cal) target-hour calendar or None. Shuffles across samples."""
    base = metrics(y, predict(X, S))["MAE"]
    out = {}
    for g, cols in GROUPS.items():
        inc = []
        for _ in range(N_REPEATS):
            perm = rng.permutation(len(y))
            Xp, Sp = X.copy(), None if S is None else S.copy()
            ci = [cols_idx[c] for c in cols]
            Xp[:, :, ci] = X[perm][:, :, ci]
            if S is not None and all(c in CAL for c in cols):
                si = [CAL.index(c) for c in cols]
                Sp[:, si] = S[perm][:, si]
            inc.append(metrics(y, predict(Xp, Sp))["MAE"] - base)
        out[g] = {"mean": float(np.mean(inc)), "sd": float(np.std(inc, ddof=1)), "repeats": [float(v) for v in inc]}
    return base, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = RESULTS / ("stage5_smoke" if args.smoke else "stage5")
    fig_dir = out / "figures" if args.smoke else FIG
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    seeds = [0] if args.smoke else SEEDS
    max_epochs = 1 if args.smoke else 60
    t_start = time.perf_counter()

    d = Dataset()
    jall = np.concatenate([d.targets("train"), d.targets("val")])
    jfit, jes = inner_split(jall)
    jev = d.targets("test")
    J = {"fit": jfit, "es": jes, "ev": jev}
    y = d.y[jev]
    cols_idx = {c: k for k, c in enumerate(STEP_FEATURES)}
    names = d.flat_names(WINDOW)
    ch, lag = flat_column_groups(names)
    results = {}

    # ---------------- 1. SHAP for LightGBM (seed 0)
    model, X, fit_s = fit_lgb(d, J, 0)
    t0 = time.perf_counter()
    contrib = model.booster_.predict(X["ev"], pred_contrib=True)        # (n, n_features + 1); last = expected value
    shap_s = time.perf_counter() - t0
    sv = contrib[:, :-1]
    assert np.allclose(contrib.sum(1), model.predict(X["ev"]), atol=1e-6), "SHAP values do not add up"
    mean_abs = np.abs(sv).mean(0)
    top = np.argsort(mean_abs)[::-1][:20]
    by_group = pd.Series(mean_abs).groupby([group_of(c) for c in ch]).sum().sort_values(ascending=False)
    lag_ser = pd.Series(mean_abs).groupby([str(l) for l in lag]).sum()
    results["shap_lightgbm"] = {
        "test_MAE": metrics(y, model.predict(X["ev"]))["MAE"], "fit_s": fit_s, "shap_s": shap_s,
        "expected_value": float(contrib[0, -1]),
        "top20_features": [{"feature": names[k], "mean_abs_shap": float(mean_abs[k])} for k in top],
        "by_group_sum_mean_abs": by_group.to_dict(),
        "by_lag_sum_mean_abs": lag_ser.to_dict(),
        "share_by_group_pct": (100 * by_group / by_group.sum()).round(2).to_dict(),
    }
    pd.DataFrame(sv, columns=names, index=d.index[jev]).iloc[:, top].to_csv(out / "shap_top20_values_test.csv")
    print("SHAP done", by_group.round(4).to_dict(), flush=True)

    # Figure: SHAP by channel group + heatmap channel x lag
    heat = pd.DataFrame({"ch": ch, "lag": [str(l) for l in lag], "v": mean_abs}).pivot_table(
        index="ch", columns="lag", values="v", aggfunc="sum")
    lag_cols = [str(k) for k in range(WINDOW - 1, -1, -1)] + ["target hour"]
    heat = heat.reindex(index=STEP_FEATURES, columns=lag_cols)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.6]})
    by_group[::-1].plot.barh(ax=ax[0], color="#3b6ea5")
    ax[0].set_xlabel("Sum of mean |SHAP| (kW)")
    ax[0].set_title("(a) LightGBM: contribution by input group")
    im = ax[1].imshow(heat.to_numpy(), aspect="auto", cmap="viridis")
    ax[1].set_yticks(range(len(heat.index)), heat.index, fontsize=7)
    ax[1].set_xticks(range(len(lag_cols)), [c if c == "target hour" else f"t-{c}" for c in lag_cols], rotation=90, fontsize=6)
    ax[1].set_title("(b) Mean |SHAP| by channel and lag")
    fig.colorbar(im, ax=ax[1], label="kW")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_shap_lightgbm.png", dpi=300)
    plt.close(fig)

    # ---------------- 2. permutation importance: GRU and LightGBM (seed 0 models)
    rng = np.random.default_rng(0)
    Xh = d.frame.to_numpy(np.float32)[(jev - 1)[:, None] + np.arange(-WINDOW + 1, 1)[None, :]]   # (n, 24, 15) raw
    Sc = d.target_calendar(jev)

    def lgb_predict(Xr, S):
        return model.predict(np.hstack([Xr.reshape(len(Xr), -1), S]))

    base_l, perm_l = permutation_importance(lgb_predict, Xh, Sc, y, cols_idx, rng)

    S = Seq(d, d.bounds["val"][1], WINDOW)
    hp = best_params("GRU")
    p_gru, info_gru, gru = fit_seq("GRU", hp, 0, S, jfit, jes, jev, 1, max_epochs=max_epochs, return_model=True)
    mean = d.frame.iloc[:d.bounds["val"][1]].mean().to_numpy(np.float32)
    std = d.frame.iloc[:d.bounds["val"][1]].std().replace(0, 1.0).to_numpy(np.float32)
    gru.eval()

    def gru_predict(Xr, Sr):
        xs = torch.from_numpy((Xr - mean) / std).to(DEV)
        ss = torch.from_numpy(Sr.astype(np.float32)).to(DEV)
        with torch.no_grad():
            p = np.concatenate([gru(xs[k:k + 8192], ss[k:k + 8192]).cpu().numpy() for k in range(0, len(xs), 8192)])
        return p * S.s + S.m

    gap = float(np.max(np.abs(gru_predict(Xh, Sc) - p_gru))); print("GRU re-prediction max abs diff", gap, flush=True)
    assert gap < 1e-3, "GRU re-prediction mismatch"
    base_g, perm_g = permutation_importance(gru_predict, Xh, Sc, y, cols_idx, rng)
    results["permutation"] = {"n_repeats": N_REPEATS, "LightGBM": {"base_MAE": base_l, "groups": perm_l},
                              "GRU": {"base_MAE": base_g, "groups": perm_g}}
    print("permutation done", flush=True)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    gl = list(GROUPS)
    order = sorted(gl, key=lambda g: perm_g[g]["mean"])
    yy = np.arange(len(order))
    ax.barh(yy - 0.2, [perm_l[g]["mean"] for g in order], 0.4, xerr=[perm_l[g]["sd"] for g in order],
            label="LightGBM", color="#3b6ea5")
    ax.barh(yy + 0.2, [perm_g[g]["mean"] for g in order], 0.4, xerr=[perm_g[g]["sd"] for g in order],
            label="GRU", color="#d9822b")
    ax.set_yticks(yy, order, fontsize=8)
    ax.set_xlabel("Increase in test MAE when shuffled (kW)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_permutation_importance.png", dpi=300)
    plt.close(fig)

    # ---------------- 3. ablations
    abl = []
    original = d.frame.copy()
    for name, cols in ABLATIONS.items():
        d.frame = original.copy()
        for c in cols:
            d.frame[c] = 0.0
        for model_name in ["LightGBM", "GRU"]:
            runs = []
            for seed in seeds:
                if model_name == "LightGBM":
                    m, Xa, fs = fit_lgb(d, J, seed)
                    p, info = m.predict(Xa["ev"]), {"train_s": fs}
                else:
                    Sa = Seq(d, d.bounds["val"][1], WINDOW)
                    p, info = fit_seq("GRU", hp, seed, Sa, jfit, jes, jev, 1, max_epochs=max_epochs)
                runs.append({"seed": seed, **metrics(y, p), **info})
            abl.append({"ablation": name, "removed": cols, "model": model_name, "runs": runs})
            print("ablation", name, model_name, round(np.mean([r["MAE"] for r in runs]), 4), flush=True)
            (out / "ablation.json").write_text(json.dumps(abl, indent=2))
    d.frame = original

    results["notes"] = {
        "shap": "exact TreeSHAP via LightGBM pred_contrib; additivity checked (atol 1e-6)",
        "permutation": "shuffle across test samples; history columns over all 24 lags; calendar groups also shuffle the target-hour value",
        "ablation": "removed group replaced by constant 0 before training (and before scaling)",
        "gru_choice": "GRU = best neural model on validation in Stage 2 (LSTM was 0.0024 kW better on test)",
    }
    env = environment()
    if DEV.type == "cuda":
        env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    results["run"] = {"environment": env, "seeds": seeds, "max_epochs": max_epochs,
                      "total_s": round(time.perf_counter() - t_start, 1)}
    (out / "explainability.json").write_text(json.dumps(results, indent=2, default=str))
    print("done", results["run"]["total_s"], flush=True)


if __name__ == "__main__":
    main()
