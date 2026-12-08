"""Stage 7: manuscript figures (300 dpi) built only from saved result files.

Writes to results/figures/:
  fig_actual_vs_predicted.png   (a) one test week, top models; (b) scatter, LightGBM vs GRU
  fig_residuals.png             residual distributions of every learned model (test, h=1)
  fig_peak_tradeoff.png         (a) overall vs peak MAE for every Stage 3 objective (validation);
                                (b) peak MAE and peak bias on test, h=1
  fig_horizons.png              test MAE by horizon
  fig_rolling_origin.png        rolling-origin MAE per quarter
  fig_data_scaling.png          data-scaling curve
  fig_permutation_importance.png permutation importance (redrawn with hatching)
Run from src/:  ../.venv/Scripts/python.exe make_figures.py
"""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import RESULTS, Dataset

FIG = RESULTS / "figures"
S3, S4 = RESULTS / "stage3", RESULTS / "stage4"
# fixed entity -> colour (validated default categorical order); actual load in near-black
C = {"LightGBM": "#257de0", "GRU": "#f47230", "CatBoost": "#00b894", "XGBoost": "#f2a600",
     "LSTM": "#ee7fac", "Random forest": "#008a17", "PatchTST-style Transformer": "#6a4ce2", "TCN": "#ec4647",
     "Naive": "#999999", "Seasonal naive": "#cccccc", "actual": "#191919"}
SHORT = {"PatchTST-style Transformer": "Transformer"}
# IJ-AI requires patterns, not colour alone: every model also gets its own line style, marker and hatch
LS = {"LightGBM": ("-", "o"), "GRU": ("--", "s"), "CatBoost": ("-.", "^"), "XGBoost": (":", "v"),
      "LSTM": ((0, (5, 1, 1, 1)), "D"), "Random forest": ((0, (1, 1)), "P"), "PatchTST-style Transformer": ((0, (8, 2)), "X"),
      "TCN": ((0, (3, 1, 1, 1, 1, 1)), "*"), "Naive": ("--", "."), "Seasonal naive": (":", "."), "actual": ("-", None)}
HATCH = {"LightGBM": "", "GRU": "///", "CatBoost": "\\\\", "XGBoost": "xx", "LSTM": "..", "Random forest": "--",
         "PatchTST-style Transformer": "++", "TCN": "oo"}
LEARNED = ["Random forest", "LightGBM", "XGBoost", "CatBoost", "GRU", "LSTM", "TCN", "PatchTST-style Transformer"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "lines.linewidth": 1.4})


def seed_mean(P, model):
    cols = [c for c in P.columns if c.startswith(f"{model} | s")]
    return P[cols].mean(axis=1)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=300)
    plt.close(fig)
    print("wrote", name)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = Dataset()
    T = json.load(open(S4 / "test_metrics.json"))
    P1 = pd.read_csv(S4 / "test_predictions_h1.csv", index_col=0, parse_dates=True)
    y1 = pd.Series(d.y[d.targets("test", 1)], index=P1.index)

    # ---- actual vs predicted
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.3, 1]})
    wk = slice("2010-07-05", "2010-07-11 23:00")
    ax[0].plot(y1[wk].index, y1[wk], color=C["actual"], lw=1.8, label="Actual")
    for m in ["LightGBM", "CatBoost", "LSTM", "GRU"]:
        ax[0].plot(y1[wk].index, seed_mean(P1, m)[wk], color=C[m], lw=1.1, ls=LS[m][0], label=m)
    ax[0].set_ylabel("Global active power (kW)")
    ax[0].set_title("(a) One test week, 1 h ahead (5-11 July 2010)", loc="left")
    ax[0].legend(ncol=5, loc="upper left", fontsize=8)
    ax[0].tick_params(axis="x", labelrotation=30)
    for m, mk in [("GRU", "s"), ("LightGBM", "o")]:
        ax[1].scatter(y1, seed_mean(P1, m), s=3, alpha=0.18, color=C[m], marker=mk, label=m, rasterized=True)
    lim = [0, float(y1.max()) * 1.02]
    ax[1].plot(lim, lim, color="#666666", lw=1, ls="--")
    ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    ax[1].set_xlabel("Actual (kW)"); ax[1].set_ylabel("Predicted (kW)")
    ax[1].set_title("(b) All test hours", loc="left")
    ax[1].legend(markerscale=4, loc="upper left")
    save(fig, "fig_actual_vs_predicted.png")

    # ---- residuals
    fig, ax = plt.subplots(figsize=(8, 3.6))
    res = [seed_mean(P1, m) - y1 for m in LEARNED]
    bp = ax.boxplot(res, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.55,
                    medianprops={"color": "#191919"})
    for patch, m in zip(bp["boxes"], LEARNED):
        patch.set_facecolor(C[m]); patch.set_alpha(0.75); patch.set_edgecolor("#333333"); patch.set_hatch(HATCH[m])
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(range(1, len(LEARNED) + 1), [SHORT.get(m, m) for m in LEARNED])
    ax.set_ylabel("Residual, predicted - actual (kW)")
    ax.set_title("Test residuals, 1 h ahead (box: quartiles; whiskers: 5th-95th percentile)", loc="left")
    save(fig, "fig_residuals.png")

    # ---- peak trade-off (validation, Stage 3) + test peak bars
    V = json.load(open(S3 / "variants.json"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    mk = {"MSE": "o", "quantile": "s", "asymmetric": "^", "peak-weighted": "D", "hybrid": "P"}
    for model in ["LightGBM", "GRU"]:
        for r in [r for r in V if r["model"] == model]:
            x = np.mean([z["MAE"] for z in r["runs"]]); yv = np.mean([z["peak_MAE"] for z in r["runs"]])
            if x > 0.55:                                  # tau=0.9 lies far off-scale; listed in Table
                continue
            ax[0].scatter(x, yv, s=46, marker=mk[r["kind"]], color=C[model], edgecolor="#ffffff", lw=1.2, zorder=3)
            if r["kind"] == "MSE" or r["param"] in (0.5, 0.7, 4, 8):
                lab = {"MSE": "MSE"}.get(r["kind"], f"{r['kind'][0]}{'=' if True else ''}{r['param']}")
                lab = lab.replace("a=", "α=").replace("p=", "β=").replace("q=", "τ=")
                ax[0].annotate(lab, (x, yv), textcoords="offset points", xytext=(5, 3), fontsize=7, color="#444444")
    for k, m in mk.items():
        ax[0].scatter([], [], marker=m, color="#666666", label=k)
    ax[0].scatter([], [], color=C["LightGBM"], label="LightGBM"); ax[0].scatter([], [], color=C["GRU"], label="GRU")
    ax[0].set_xlabel("Overall MAE (kW)"); ax[0].set_ylabel("Peak MAE, top 25% of hours (kW)")
    ax[0].set_title("(a) Accuracy-peak trade-off, validation (τ=0.9 off-scale)", loc="left")
    ax[0].legend(fontsize=7, ncol=2)
    names = [("LightGBM", "LightGBM\nMSE"), ("LightGBM asymmetric alpha=2", "LightGBM\nα=2"),
             ("LightGBM asymmetric alpha=4", "LightGBM\nα=4"), ("LightGBM peak-weighted beta=4", "LightGBM\nβ=4"),
             ("GRU", "GRU\nMSE"), ("GRU asymmetric alpha=2", "GRU\nα=2"), ("GRU asymmetric alpha=4", "GRU\nα=4"),
             ("GRU peak-weighted beta=4", "GRU\nβ=4")]
    t1 = {r["model"]: r for r in T if r["horizon"] == 1}
    pm = [np.mean([z["peak_MAE"] for z in t1[n]["runs"]]) for n, _ in names]
    pb = [np.mean([z["peak_bias"] for z in t1[n]["runs"]]) for n, _ in names]
    xx = np.arange(len(names))
    cols = [C["LightGBM"] if n.startswith("LightGBM") else C["GRU"] for n, _ in names]
    hs = ["" if n.startswith("LightGBM") else "///" for n, _ in names]
    for k in range(len(names)):
        ax[1].bar(xx[k] - 0.2, pm[k], 0.38, color=cols[k], edgecolor="#333333", lw=0.6, hatch=hs[k])
        ax[1].bar(xx[k] + 0.2, pb[k], 0.38, color=cols[k], alpha=0.35, edgecolor="#333333", lw=0.6, hatch=hs[k] + "..")
    from matplotlib.patches import Patch
    hnd = [Patch(fc=C["LightGBM"], ec="#333333", label="LightGBM"), Patch(fc=C["GRU"], ec="#333333", hatch="///", label="GRU"),
           Patch(fc="#999999", ec="#333333", label="Peak MAE (left bar, solid)"),
           Patch(fc="#999999", alpha=0.35, ec="#333333", hatch="..", label="Peak bias (right bar, pale, dotted)")]
    ax[1].axhline(0, color="#666666", lw=0.8)
    ax[1].set_xticks(xx, [l for _, l in names], fontsize=7)
    ax[1].set_ylabel("kW")
    ax[1].set_title("(b) Peak hours on test, 1 h ahead", loc="left")
    ax[1].legend(handles=hnd, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save(fig, "fig_peak_tradeoff.png")

    # ---- horizons
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    H = [1, 3, 6, 24]
    for m in LEARNED + ["Seasonal naive"]:
        v = [np.mean([z["MAE"] for z in next(r for r in T if r["horizon"] == h and r["model"] == m)["runs"]]) for h in H]
        ax.plot(range(4), v, marker=LS[m][1], ms=5, color=C[m], label=SHORT.get(m, m), ls=LS[m][0])
    v = [np.mean([z["MAE"] for z in next(r for r in T if r["horizon"] == h and r["model"] == "LightGBM quantile tau=0.5")["runs"]]) for h in H]
    ax.plot(range(4), v, marker="h", ms=6, mfc="white", color=C["LightGBM"], ls=":", lw=2, label="LightGBM τ=0.5")
    ax.set_xticks(range(4), [f"{h} h" for h in H]); ax.set_ylabel("Test MAE (kW)"); ax.set_xlabel("Forecast horizon")
    ax.legend(fontsize=7, ncol=2)
    save(fig, "fig_horizons.png")

    # ---- rolling origin
    R = pd.DataFrame(json.load(open(S4 / "rolling_origin.json"))).pivot(index="fold", columns="model", values="MAE")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for m in LEARNED + ["Naive"]:
        ax.plot(range(len(R)), R[m], marker=LS[m][1], ms=4.5, color=C[m], label=SHORT.get(m, m), ls=LS[m][0])
    ax.set_xticks(range(len(R)), R.index, rotation=45); ax.set_ylabel("MAE (kW), 1 h ahead")
    ax.legend(fontsize=7, ncol=3)
    save(fig, "fig_rolling_origin.png")

    # ---- data scaling
    Dsc = json.load(open(S4 / "data_scaling.json"))
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for m in ["LightGBM", "LSTM", "PatchTST-style Transformer"]:
        rr = sorted([r for r in Dsc if r["model"] == m], key=lambda r: r["fraction"])
        mu = [np.mean([z["MAE"] for z in r["runs"]]) for r in rr]
        sd = [np.std([z["MAE"] for z in r["runs"]], ddof=1) for r in rr]
        ax.errorbar([100 * r["fraction"] for r in rr], mu, yerr=sd, marker=LS[m][1], ms=5, capsize=3, color=C[m], ls=LS[m][0], label=SHORT.get(m, m))
    ax.set_xticks([25, 50, 75, 100], ["25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of most recent train+val data"); ax.set_ylabel("Test MAE (kW), 1 h ahead")
    ax.legend()
    save(fig, "fig_data_scaling.png")

    # ---- permutation importance (redrawn from results/stage5/explainability.json with hatching)
    E = json.load(open(RESULTS / "stage5" / "explainability.json"))["permutation"]
    pl, pg = E["LightGBM"]["groups"], E["GRU"]["groups"]
    order = sorted(pg, key=lambda g: pg[g]["mean"])
    yy = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(yy - 0.2, [pl[g]["mean"] for g in order], 0.4, xerr=[pl[g]["sd"] for g in order], label="LightGBM",
            color=C["LightGBM"], edgecolor="#333333", lw=0.6)
    ax.barh(yy + 0.2, [pg[g]["mean"] for g in order], 0.4, xerr=[pg[g]["sd"] for g in order], label="GRU",
            color=C["GRU"], edgecolor="#333333", lw=0.6, hatch="///")
    ax.set_yticks(yy, order, fontsize=8)
    ax.set_xlabel("Increase in test MAE when shuffled (kW)")
    ax.legend()
    save(fig, "fig_permutation_importance.png")


if __name__ == "__main__":
    main()
