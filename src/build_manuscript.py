"""Stage 7: build revision/Manuscript_IJAI.docx (IAES IJ-AI Word template) from revision/manuscript_source.md.

Every table is computed here from the saved result files (no number is typed by hand).
Citations [@key] are numbered in order of first appearance (IEEE style) from revision/references.json.
Also writes results/figures/fig_pipeline.png and revision/manuscript_numbers.json (all table values).
Run from src/:  ../.venv/Scripts/python.exe build_manuscript.py
"""

import json
import re
from copy import deepcopy

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

from pipeline import RESULTS

ROOT = RESULTS.parent
REV = ROOT / "revision"
FIG = RESULTS / "figures"
S2, S3, S4, S5, S6 = (RESULTS / f"stage{i}" for i in (2, 3, 4, 5, 6))
SHORT = {"PatchTST-style Transformer": "Transformer"}
STD = ["Naive", "Seasonal naive", "Random forest", "LightGBM", "XGBoost", "CatBoost", "GRU", "LSTM", "TCN",
       "PatchTST-style Transformer"]
LEARNED = STD[2:]
FIGS = {"FIG_PIPELINE": "fig_pipeline.png", "FIG_HORIZONS": "fig_horizons.png", "FIG_AVP": "fig_actual_vs_predicted.png",
        "FIG_RESID": "fig_residuals.png", "FIG_ROLLING": "fig_rolling_origin.png", "FIG_SCALING": "fig_data_scaling.png",
        "FIG_PEAK": "fig_peak_tradeoff.png", "FIG_SHAP": "fig_shap_lightgbm.png", "FIG_PERM": "fig_permutation_importance.png"}
NUMBERS = {}


def load(p):
    return json.load(open(p))


def ms(runs, k):
    v = np.array([r[k] for r in runs], float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def f(m, s=None, d=3):
    return f"{m:.{d}f}" if s is None or s == 0 else f"{m:.{d}f} ± {s:.{d}f}"


# ------------------------------------------------------------------ tables
def t_stage2():
    rows = []
    for m in LEARNED:
        r = load(S2 / f"{m.replace(' ', '_')}.json")
        mae = ms(r["final"], "MAE")
        rep = r["best_params"].get("representation", "sequence" if m in ("GRU", "LSTM", "TCN", "PatchTST-style Transformer") else "")
        rows.append([SHORT.get(m, m), rep, str(r["n_trials"]), f(*mae, 4), f(*ms(r["final"], "peak_MAE"))])
        NUMBERS[f"val_MAE {m}"] = mae[0]
    for m, fn in [("Naive", "Naive_t-1"), ("Seasonal naive", "Seasonal_naive_t-24")]:
        r = load(S2 / f"{fn}.json")
        runs = r.get("final") or r.get("runs") or [r]
        rows.append([m, "-", "-", f(ms(runs, "MAE")[0], d=4), f(ms(runs, "peak_MAE")[0])])
    rows.sort(key=lambda x: float(x[3].split()[0]))
    return ("Table 1. Validation results after equal-budget tuning, 1 hour ahead (mean ± standard deviation over seeds 0-2; kW).",
            ["Model", "Input", "Trials", "MAE", "Peak MAE"], rows)


def test_row(T, h, m):
    return next(r for r in T if r["horizon"] == h and r["model"] == m)


def t_test_h1(T):
    rows = []
    for m in STD + ["LightGBM quantile tau=0.5"]:
        R = test_row(T, 1, m)["runs"]
        rows.append([SHORT.get(m, m).replace("quantile tau=0.5", "τ = 0.5"), f(*ms(R, "MAE"), 4), f(ms(R, "RMSE")[0], d=4),
                     f(ms(R, "R2")[0]), f(ms(R, "WAPE_pct")[0], d=1), f(ms(R, "peak_MAE")[0]), f(ms(R, "peak_bias")[0])])
        for k in ("MAE", "RMSE", "R2", "WAPE_pct", "peak_MAE", "peak_bias"):
            NUMBERS[f"test_h1 {m} {k}"] = ms(R, k)[0]
    rows.sort(key=lambda x: float(x[1].split()[0]))
    return ("Table 2. Test accuracy 1 hour ahead (mean over seeds 0-2; ± is the seed standard deviation). "
            "MAE, RMSE and peak values in kW; WAPE in %. τ = 0.5 is the median-quantile LightGBM of Section 3.4.",
            ["Model", "MAE", "RMSE", "R²", "WAPE", "Peak MAE", "Peak bias"], rows)


def t_horizons(T):
    dm = load(S4 / "dm_standard_models.json")
    best = {}
    for h in (1, 3, 6, 24):
        mae = {m: ms(test_row(T, h, m)["runs"], "MAE")[0] for m in STD}
        best[h] = min(mae, key=mae.get)
    rows = []
    for m in STD + ["LightGBM quantile tau=0.5"]:
        row = [SHORT.get(m, m).replace("quantile tau=0.5", "τ = 0.5")]
        for h in (1, 3, 6, 24):
            v = ms(test_row(T, h, m)["runs"], "MAE")[0]
            NUMBERS[f"test_h{h} {m} MAE"] = v
            cell = f(v, d=4)
            if m == best[h]:
                cell += " *"
            elif m in STD:
                ps = [r["p"] for r in dm if r["horizon"] == h and r["other"] == m]
                if ps and max(ps) >= 0.05:
                    cell += " ns"
            row.append(cell)
        rows.append(row)
    return ("Table 3. Test MAE (kW) by horizon, mean over seeds. * best standard model at that horizon; "
            "ns: not significantly worse than the best (Diebold-Mariano p ≥ 0.05 for at least one seed). "
            "LightGBM τ = 0.5 was significantly better than every standard model at every horizon.",
            ["Model", "1 h", "3 h", "6 h", "24 h"], rows)


def t_resolution():
    R = load(S4 / "resolution.json")
    rows = []
    for fr in ("15min", "30min", "1h"):
        sub = {r["model"]: ms(r["runs"], "MAE")[0] for r in R if r["freq"] == fr}
        n = next(r["n_test"] for r in R if r["freq"] == fr)
        skill = 100 * (1 - sub["LightGBM"] / sub["Naive"])
        NUMBERS[f"resolution {fr}"] = {**sub, "skill_LightGBM_pct": skill}
        rows.append([fr.replace("min", " min").replace("1h", "60 min"), str(n), f(sub["Naive"], d=4),
                     f(sub["LightGBM"], d=4), f(sub["GRU"], d=4), f(skill, d=1)])
    return ("Table 4. Test MAE (kW) one step ahead at three resolutions (24-hour input window in each case). "
            "Skill is the reduction in MAE of LightGBM relative to the naive forecast (%).",
            ["Resolution", "Test targets", "Naive", "LightGBM", "GRU", "Skill (%)"], rows)


def t_peak(T):
    names = ["LightGBM", "LightGBM quantile tau=0.5", "LightGBM asymmetric alpha=2", "LightGBM asymmetric alpha=4",
             "LightGBM peak-weighted beta=4", "GRU", "GRU quantile tau=0.5", "GRU asymmetric alpha=2",
             "GRU asymmetric alpha=4", "GRU peak-weighted beta=4"]
    rows = []
    for n in names:
        R = test_row(T, 1, n)["runs"]
        reg = test_row(T, 1, n)["regimes"]
        low = np.mean([g["low (<P25)"]["bias"] for g in reg])
        mid = np.mean([g["mid (P25-P75)"]["bias"] for g in reg])
        lab = (n.replace("quantile tau=", "τ = ").replace("asymmetric alpha=", "asymmetric α = ")
               .replace("peak-weighted beta=", "peak-weighted β = "))
        if lab in ("LightGBM", "GRU"):
            lab += " (MSE)"
        rows.append([lab, f(ms(R, "MAE")[0], d=4), f(ms(R, "RMSE")[0], d=4), f(ms(R, "WAPE_pct")[0], d=1), f(low), f(mid)])
        NUMBERS[f"peak {n}"] = {"MAE": ms(R, "MAE")[0], "peak_MAE": ms(R, "peak_MAE")[0],
                                "peak_bias": ms(R, "peak_bias")[0], "low_bias": low, "mid_bias": mid}
    return ("Table 5. Overall accuracy and bias outside the peaks for the peak-aware objectives on test data, 1 hour ahead "
            "(mean over seeds; kW, WAPE in %). Low hours are targets below P25, mid hours between P25 and P75; peak errors are "
            "shown in Figure 6(b).", ["Model and objective", "MAE", "RMSE", "WAPE", "Low-load bias", "Mid-load bias"], rows)


def t_ablation():
    A = load(S5 / "ablation.json")
    base = {m: ms(next(r for r in A if r["model"] == m and r["ablation"].startswith("None"))["runs"], "MAE")[0]
            for m in ("LightGBM", "GRU")}
    rows = []
    for ab in dict.fromkeys(r["ablation"] for r in A):
        row = [ab]
        for m in ("LightGBM", "GRU"):
            r = next((r for r in A if r["model"] == m and r["ablation"] == ab), None)
            if r is None:
                row.append("-"); continue
            mu, sd = ms(r["runs"], "MAE")
            row.append(f(mu, sd, 4) if ab.startswith("None") else f"{mu - base[m]:+.4f} (± {sd:.4f})")
            NUMBERS[f"ablation {m} {ab}"] = mu - base[m]
        rows.append(row)
    return ("Table 6. Feature ablation on test data, 1 hour ahead. First row: MAE of the full model (kW); other rows: "
            "change in MAE when the group is removed (± seed standard deviation of the ablated model).",
            ["Removed group", "LightGBM", "GRU"], rows)


def t_timing():
    C, G = load(S6 / "timing_cpu.json")["rows"], load(S6 / "timing_cuda.json")["rows"]
    rows = []
    for m in LEARNED:
        c = [r for r in C if r["model"] == m]
        g = [r for r in G if r["model"] == m]
        tr = ms(c, "train_s")
        rows.append([SHORT.get(m, m), f(*tr, 1), f(ms(g, "train_s")[0], ms(g, "train_s")[1], 1) if g else "-",
                     f(1000 * ms(c, "batch_infer_s")[0], d=1), f(ms(c, "latency_ms_median")[0], d=2),
                     f(ms(c, "model_bytes")[0] / 1e6, d=2)])
        NUMBERS[f"timing {m}"] = {"cpu_train_s": tr[0], "gpu_train_s": ms(g, "train_s")[0] if g else None,
                                  "latency_ms": ms(c, "latency_ms_median")[0]}
    lg = NUMBERS["timing LightGBM"]["cpu_train_s"]
    NUMBERS["speedup"] = {"LSTM_cpu": NUMBERS["timing LSTM"]["cpu_train_s"] / lg,
                          "GRU_cpu": NUMBERS["timing GRU"]["cpu_train_s"] / lg,
                          "GRU_gpu_vs_LightGBM_cpu": NUMBERS["timing GRU"]["gpu_train_s"] / lg}
    return ("Table 7. Computational cost, 1 hour ahead (mean ± standard deviation over three fits). Training on the "
            "processor (CPU) and graphics card (GPU); inference times on the CPU for the 4,981 test hours (batch) and "
            "for one request (median latency).",
            ["Model", "Train CPU (s)", "Train GPU (s)", "Batch (ms)", "Latency (ms)", "Size (MB)"], rows)


TREES = ["Random forest", "LightGBM", "XGBoost", "CatBoost"]
NEURAL = ["GRU", "LSTM", "TCN", "PatchTST-style Transformer"]
ABBR = {"Random forest": "RF", "LightGBM": "LGBM", "XGBoost": "XGB", "CatBoost": "CB", "GRU": "GRU", "LSTM": "LSTM",
        "TCN": "TCN", "PatchTST-style Transformer": "Tr"}


def t_refit():
    """Second dataset: REFIT Houses 1-5, from results/refit/house{N}/ (test_metrics.json, dm_h{h}.json)."""
    rows = []
    for n in range(1, 6):
        T = load(RESULTS / "refit" / f"house{n}" / "test_metrics.json")
        for h in (1, 24):
            dm = load(RESULTS / "refit" / f"house{n}" / f"dm_h{h}.json")
            mae = {r["model"]: ms(r["runs"], "MAE")[0] for r in T if r["horizon"] == h}
            pk = {r["model"]: ms(r["runs"], "peak_MAE")[0] for r in T if r["horizon"] == h}
            best = min(STD, key=mae.get)
            notsig = {x["other"] for x in dm if x["group"] == "standard" and x["p"] >= 0.05}

            def cell(m):
                tag = " *" if m == best else (" ns" if m in notsig else "")
                return f"{mae[m]:.4f} ({ABBR[m]}){tag}"
            bt, bn = min(TREES, key=mae.get), min(NEURAL, key=mae.get)
            base = "Naive" if h == 1 else "Seasonal naive"
            q = "LightGBM quantile tau=0.5"
            n_test = next(r for r in T if r["horizon"] == h and r["model"] == "LightGBM")["runs"][0]["n"]
            rows.append([str(n), f"{h} h", str(n_test), f(mae[base], d=4), cell(bt), cell(bn), f(mae["LightGBM"], d=4),
                         f(mae[q], d=4), f"{pk['LightGBM']:.3f} / {pk[q]:.3f}"])
            NUMBERS[f"refit h{h} house{n}"] = {"MAE": mae, "peak_MAE": pk, "best_standard": best,
                                               "not_significant_vs_best": sorted(notsig)}
    return ("Table 8. Second dataset (REFIT Houses 1-5): test MAE (kW), mean over seeds 0-2. Baseline is the naive "
            "forecast at 1 h and the seasonal naive at 24 h. * best of the ten standard models; ns: not significantly "
            "worse than the best (Diebold-Mariano p ≥ 0.05 for at least one seed). RF random forest, LGBM LightGBM, "
            "XGB XGBoost, CB CatBoost, Tr Transformer. Last column: peak MAE of LightGBM / LightGBM τ = 0.5.",
            ["House", "Horizon", "Test targets", "Baseline", "Best tree", "Best deep", "LightGBM", "τ = 0.5",
             "Peak MAE"], rows)


def t_literature(T):
    lg = test_row(T, 1, "LightGBM")["runs"]
    q = test_row(T, 1, "LightGBM quantile tau=0.5")["runs"]
    return ("Table 9. Published results on the same dataset. Protocols differ (resolution, split, preprocessing, "
            "metric definitions), so the values are not directly comparable.",
            ["Study", "Resolution and split", "Best model", "MAE (kW)", "RMSE (kW)", "Notes"],
            [["Nathan and Pathmanaban [@nathan2026]", "Hourly", "CNN-LSTM", "0.3214", "0.4766",
              "Asymmetric loss for transformers; peak = load > 2.0 kW"],
             ["Abbas et al. [@abbas2026]", "Hourly", "CNN-Transformer", "0.1555", "0.2143", "Different preprocessing and split"],
             ["This study", "Hourly, chronological 70/15/15, leakage-free", "LightGBM", f(ms(lg, "MAE")[0], d=4),
              f(ms(lg, "RMSE")[0], d=4), "Equal tuning; mean of 3 seeds"],
             ["This study", "As above", "LightGBM, τ = 0.5", f(ms(q, "MAE")[0], d=4), f(ms(q, "RMSE")[0], d=4),
              "Median-quantile objective"]])


# ------------------------------------------------------------------ pipeline figure
def fig_pipeline():
    steps = ["Minute data\n2,075,259 rows", "Hourly means\n(<30 min observed\n= missing)",
             "Chronological split\n70 / 15 / 15", "Causal forward-fill\ninside each split", "Scaler fitted\non train only",
             "Tune: 50 TPE trials\nper model (val MAE)", "Refit on train+val\nseeds 0, 1, 2",
             "Test at 1, 3, 6, 24 h\n(imputed hours\nnot scored)"]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.set_xlim(0, 4); ax.set_ylim(0, 2); ax.axis("off")
    for i, s in enumerate(steps):
        x, y = i % 4, 1 - i // 4
        ax.add_patch(plt.Rectangle((x + 0.08, y + 0.15), 0.8, 0.7, fc="#eaf2fc", ec="#257de0", lw=1.2))
        ax.text(x + 0.48, y + 0.5, s, ha="center", va="center", fontsize=9)
        if i % 4 < 3:
            ax.annotate("", (x + 1.08, y + 0.5), (x + 0.88, y + 0.5), arrowprops={"arrowstyle": "->", "color": "#444444"})
    ax.annotate("", (0.48, 0.85), (3.48, 1.15), arrowprops={"arrowstyle": "->", "color": "#444444",
                                                          "connectionstyle": "angle,angleA=-90,angleB=180,rad=0"})
    fig.tight_layout(); fig.savefig(FIG / "fig_pipeline.png", dpi=300); plt.close(fig)


# ------------------------------------------------------------------ IJ-AI template assembly
TEMPLATE = REV / "template" / "ijai_template.docx"      # https://iaescore.com/gfa/ijai.docx
AUTHOR = "Ahamed Rilwan Mohaaideen"
AFFIL = "Department of Electrical and Electronics Engineering (student contribution), Kumaraguru College of Technology, Coimbatore, India"
EMAIL = "ahamril2265@gmail.com"
TITLE_SHORT = "Peak-aware gradient boosting and deep learning for household load forecasting"
MONTHS = ["Jan.", "Feb.", "Mar.", "Apr.", "May", "Jun.", "Jul.", "Aug.", "Sep.", "Oct.", "Nov.", "Dec."]
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def set_par_text(p, text, bold=None, size=None):
    """Replace a paragraph's text while keeping the formatting of its first run."""
    runs = p.runs
    if not runs:
        r = p.add_run(text)
    else:
        r = runs[0]; r.text = text
        for x in runs[1:]:
            x._r.getparent().remove(x._r)
    if bold is not None:
        r.bold = bold
    if size is not None:
        r.font.size = Pt(size)
    return r


def clone_par_after(p, text):
    new = deepcopy(p._p)
    p._p.addnext(new)
    q = Paragraph(new, p._parent)
    set_par_text(q, text)
    return q


def fill_lines(cell, lines, keep_first=True):
    """First paragraph keeps its text (label); the rest become `lines`, formatted like paragraph 2."""
    ps = cell.paragraphs
    model = ps[1] if len(ps) > 1 else ps[0]
    for q in ps[1:]:
        if q is not model:
            q._p.getparent().remove(q._p)
    last = model
    set_par_text(model, lines[0])
    for ln in lines[1:]:
        last = clone_par_after(last, ln)


def table_rules(t):
    """IJ-AI: single horizontal lines under the caption, under the column headings and at the end of the table."""
    tblPr = t._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:color"), "000000")
        b.append(e)
    for edge in ("left", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)
    for c in t.rows[0].cells:
        tcPr = c._tc.get_or_add_tcPr()
        tb = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:color"), "000000"); tb.append(e); tcPr.append(tb)


def add_runs(p, text):
    for part in re.split(r"(\*\*[^*]+\*\*)", text):
        if part.startswith("**") and part.endswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part:
            p.add_run(part)


def ref_text(k, e, cr):
    txt = e["text"]
    if k in cr and len(cr[k]["date"]) > 1:            # IEEE: "Abbrev. Month, year"
        y, m = cr[k]["date"][0], cr[k]["date"][1]
        txt = re.sub(rf", {y}$", f", {MONTHS[m - 1]} {y}", txt)
    return txt + (f", doi: {e['doi']}." if e.get("doi") else ("" if e.get("verified") else ". [TODO: no DOI; verify details]") + ("" if e["text"].endswith(".pdf") else "."))


def main():
    fig_pipeline()
    refs = load(REV / "references.json")
    cr = load(REV / "template" / "crossref_authors.json")
    src = (REV / "manuscript_source.md").read_text(encoding="utf-8")
    T = load(S4 / "test_metrics.json")
    tables = {"stage2": t_stage2(), "test_h1": t_test_h1(T), "horizons": t_horizons(T), "resolution": t_resolution(),
              "peak": t_peak(T), "ablation": t_ablation(), "timing": t_timing(), "literature": t_literature(T), "refit": t_refit()}
    order = []

    def number(text):
        def rep(mo):
            keys = [k.strip().lstrip("@") for k in mo.group(1).split(";")]
            for k in keys:
                if k not in refs:
                    raise KeyError(k)
                if k not in order:
                    order.append(k)
            nums = sorted(order.index(k) + 1 for k in keys)
            return ", ".join(f"[{n}]" for n in nums)          # IJ-AI: [1], [3]
        return re.sub(r"\[(@[^\]]+)\]", rep, text)

    doc = Document(str(TEMPLATE))
    body = doc.element.body
    info, credit, legend, bio = doc.tables[0], doc.tables[4], doc.tables[3], doc.tables[5]
    credit_x, legend_x, bio_x = deepcopy(credit._tbl), deepcopy(legend._tbl), deepcopy(bio._tbl)
    P = [p for p in doc.paragraphs if p.text.strip()]
    title_p, author_p, aff_p = P[0], P[1], P[2]
    body_model = deepcopy(next(p for p in P if p.text.startswith("The main text"))._p)
    head_model = deepcopy(next(p for p in P if p.text.startswith("INTRODUCTION"))._p)
    sub_model = deepcopy(next(p for p in P if p.text.startswith("3.1."))._p)
    ref_model = deepcopy(next(p for p in P if p.text.startswith("[1]\t"))._p)
    # keep title, author and first affiliation paragraphs and the Article Info table; drop everything else
    keep = {title_p._p, author_p._p, aff_p._p, info._tbl}
    for el in list(body):
        if el.tag == W + "sectPr" or el in keep:
            continue
        body.remove(el)
    info._tbl.addprevious(OxmlElement("w:p"))

    lines = src.splitlines()
    title = lines[0][2:].strip()
    set_par_text(title_p, title)
    set_par_text(author_p, AUTHOR)
    sup = aff_p.runs[0]
    set_par_text(aff_p, AFFIL)
    abstract = src.split("## Abstract")[1].split("**Keywords:**")[0].strip()
    kw = [k.strip() for k in src.split("**Keywords:**")[1].split("\n")[0].split(";")]
    c = info.rows[0].cells[2]; set_par_text(c.paragraphs[0], "ABSTRACT")
    set_par_text(info.rows[1].cells[2].paragraphs[0], abstract)
    fill_lines(info.rows[2].cells[0], [k[0].upper() + k[1:] for k in kw])
    for q in info.rows[2].cells[0].paragraphs:
        q.alignment = WD_ALIGN_PARAGRAPH.LEFT
    info._tbl.remove(info.rows[4]._tr)          # no corresponding author (author's instruction)
    # running footer: short title (First Author)
    for p in doc.sections[0].footer.paragraphs:
        if p.text.strip():
            set_par_text(p, f"{TITLE_SHORT} ({AUTHOR})")

    def new_par(model, text):
        el = deepcopy(model)
        for r in el.findall(W + "r"):
            el.remove(r)
        for h in el.findall(W + "hyperlink"):
            el.remove(h)
        body.find(W + "sectPr").addprevious(el)
        q = Paragraph(el, doc._body)
        if text:
            add_runs(q, text)
        return q

    def heading(text, level):
        q = new_par(head_model if level == 1 else sub_model, "")
        pPr = q._p.get_or_add_pPr()
        for n in pPr.findall(qn("w:numPr")):
            pPr.remove(n)
        q.paragraph_format.space_before = Pt(10 if level == 1 else 6)
        q.paragraph_format.keep_with_next = True
        if level == 1:
            num, _, name = text.partition(". ")
            label = f"{num}.\t{name}" if num.isdigit() else text
            if not num.isdigit():
                q.paragraph_format.left_indent = Cm(0); q.paragraph_format.first_line_indent = Cm(0)
        else:
            num, _, name = text.partition(" ")
            label = f"{num}  {name}"
        r = q.add_run(label); r.bold = True
        return q

    def body_par(text):
        q = new_par(body_model, number(text))
        return q

    for ln in src[src.index("## 1. INTRODUCTION"):].splitlines():
        ln = ln.rstrip()
        if not ln:
            continue
        if ln.startswith("### "):
            heading(ln[4:], 2)
        elif ln.startswith("## "):
            heading(ln[3:], 1)
        elif ln.startswith("!["):
            cap, key = re.match(r"!\[(.*)\]\((\w+)\)", ln).groups()
            q = new_par(body_model, ""); q.paragraph_format.first_line_indent = Cm(0)
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER; q.paragraph_format.keep_with_next = True
            width = {"FIG_PIPELINE": 12.5, "FIG_AVP": 15.5, "FIG_PEAK": 15.5, "FIG_SHAP": 15.5, "FIG_RESID": 12,
                     "FIG_ROLLING": 12.5, "FIG_SCALING": 8.5, "FIG_PERM": 10}[key]
            q.add_run().add_picture(str(FIG / FIGS[key]), width=Cm(width))
            q = new_par(body_model, number(cap)); q.paragraph_format.first_line_indent = Cm(0)
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER; q.paragraph_format.space_after = Pt(6)
        elif ln.startswith("{{TABLE:"):
            cap, head, rows = tables[ln[8:-2]]
            q = new_par(body_model, number(cap)); q.paragraph_format.first_line_indent = Cm(0)
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER; q.paragraph_format.keep_with_next = True
            q.paragraph_format.space_before = Pt(6)
            t = doc.add_table(rows=1 + len(rows), cols=len(head)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
            body.find(W + "sectPr").addprevious(t._tbl)
            for j, h in enumerate(head):
                t.rows[0].cells[j].text = h; t.rows[0].cells[j].paragraphs[0].runs[0].bold = True
            for r_, row in enumerate(rows, 1):
                for j, v in enumerate(row):
                    t.rows[r_].cells[j].text = number(v)
            for row in t.rows:
                for cc in row.cells:
                    for pp in cc.paragraphs:
                        pp.paragraph_format.first_line_indent = Cm(0)
                        for rr in pp.runs:
                            rr.font.size = Pt(8); rr.font.name = "Times New Roman"
            table_rules(t)
            t.autofit = False
            ln_ = [max(max(len(w) for w in str(x).split()) if str(x).split() else 1 for x in [head[j]] + [r[j] for r in rows])
                   for j in range(len(head))]
            ln_ = [max(min(L, 28), 6) + 2 for L in ln_]
            ln_ = [max(len(str(r[j])) for r in rows + [head]) if len(str(rows[0][j])) < 16 else ln_[j] for j in range(len(head))]
            ln_ = [max(L, 8) for L in ln_]
            if head[0] == "Study":
                ln_ = [26, 30, 22, 14, 14, 44]
            if head[0] == "House":
                ln_ = [8, 9, 8, 10, 15, 16, 11, 8, 13]
            for row in t.rows:
                for j, cc in enumerate(row.cells):
                    cc.width = Cm(16.0 * ln_[j] / sum(ln_))
            sp = new_par(body_model, ""); sp.paragraph_format.space_after = Pt(0)
        elif ln == "{{REFERENCES}}":
            for n, k in enumerate(order, 1):
                q = new_par(ref_model, "")
                r = q.add_run(f"[{n}]\t{ref_text(k, refs[k], cr)}"); r.font.size = Pt(8)
        elif ln == "{{CREDIT}}":
            for x in (credit_x, legend_x):
                body.find(W + "sectPr").addprevious(x)
            from docx.table import Table
            ct = Table(credit_x, doc._body)
            for row in list(ct.rows)[2:]:
                ct._tbl.remove(row._tr)
            cells = ct.rows[1].cells
            set_par_text(cells[0].paragraphs[0], AUTHOR)
            roles = ["C", "M", "So", "Va", "Fo", "I", "R", "D", "O", "E", "Vi", "Su", "P", "Fu"]
            done = {"C", "M", "So", "Va", "Fo", "I", "R", "D", "O", "E", "Vi", "P"}   # sole author; no supervisor named, no funding
            for j, role in enumerate(roles, 1):
                cells[j].paragraphs[0].text = "✓" if role in done else ""
            new_par(body_model, "")
        elif ln == "{{BIO}}":
            body.find(W + "sectPr").addprevious(bio_x)
            from docx.table import Table
            bt = Table(bio_x, doc._body)
            for row in list(bt.rows)[1:]:
                bt._tbl.remove(row._tr)
            photo, text = bt.rows[0].cells
            for r in photo.paragraphs[0].runs:
                r._r.getparent().remove(r._r)
            photo.paragraphs[0].add_run("[TODO: photo 3x4 cm]").font.size = Pt(8)
            p = text.paragraphs[0]
            runs = p.runs
            draw = [i for i, r in enumerate(runs) if r._r.xpath(".//w:drawing")]
            runs[0].text = AUTHOR
            for r in runs[1:draw[0]]:
                if not r._r.xpath(".//w:drawing"):
                    r.text = " " if r.text == " " else ""
            after = runs[draw[-1] + 1:]
            after[0].text = (f" is a student in the Department of Electrical and Electronics Engineering at Kumaraguru "
                             "College of Technology, Coimbatore, India. This article is a student research contribution. "
                             "The author's research interests include electricity load forecasting, machine learning for "
                             "energy systems and the reproducible evaluation of forecasting models. "
                             f"The author can be contacted at email: {EMAIL}.")
            for r in after[1:]:
                r._r.getparent().remove(r._r)
            # icon links point to the template's example author: reset them to placeholders
            for el in bt._tbl.iter():
                if el.tag.endswith("}hlinkClick"):
                    rid = el.get(qn("r:id"))
                    if rid and rid in doc.part.rels:
                        doc.part.rels[rid]._target = "https://orcid.org/"
        elif ln.startswith("- "):
            q = new_par(body_model, ""); q.paragraph_format.first_line_indent = Cm(-0.5)
            q.paragraph_format.left_indent = Cm(0.5)
            add_runs(q, "–\t" + number(ln[2:]))
        else:
            body_par(ln)
    out = REV / "Manuscript_IJAI.docx"
    doc.save(out)
    unused = [k for k in refs if not k.startswith("_") and k not in order]
    NUMBERS["_references_cited"] = len(order)
    NUMBERS["_references_unused"] = unused
    (REV / "manuscript_numbers.json").write_text(json.dumps(NUMBERS, indent=1, default=float))
    print("wrote", out, "| references cited:", len(order), "| unused:", unused)
    print("abstract words:", len(abstract.split()), "| title words:", len(title.split()), "| keywords:", len(kw))


if __name__ == "__main__":
    main()
