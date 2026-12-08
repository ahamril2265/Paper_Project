"""Stage 7: build revision/Response_to_Reviewers.docx (point-by-point table).

Reviewer comments are read verbatim from revision/reviewer_comments_ijai.md. Numbers in the responses
were taken from revision/manuscript_numbers.json and the Stage 1-6 result files.
Run from src/:  ../.venv/Scripts/python.exe build_response.py
"""

import re

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from pipeline import RESULTS

REV = RESULTS.parent / "revision"

R = {
    "Editor": ("The Introduction now has three parts: background (smart-meter forecasting, deep and boosted models), the problem "
               "(unequal tuning, leakage, no significance tests, peak under-prediction) and the contribution (four bullet points). "
               "It cites 21 works, most of them journal articles from 2019-2026. Results are now compared with published "
               "studies on the same dataset (Table 9), and every comparison is tested for significance.",
               "Sections 1, 3, 3.9; Table 9"),
    "D1": ("We added peak-aware learning: quantile, asymmetric, peak-weighted and hybrid classifier-regressor objectives for "
           "LightGBM and GRU, selected on validation data. On test data 1 h ahead, the median-quantile LightGBM gave the lowest "
           "MAE of all models (0.284 kW vs 0.298 kW) and was significantly better than every standard model at every horizon. "
           "The asymmetric loss cut peak MAE by 7% (α = 2, +4% overall MAE) to 17% (α = 4, +26% overall MAE). We present this "
           "as a measured trade-off, not a free gain.",
           "Sections 2.5, 3.4; Table 5; Figure 6"),
    "D2": ("We replaced the old timing with a controlled protocol: three fits per model (seeds 0-2), timing only the fit call, "
           "batch inference, and single-request latency (median of 200 calls after 10 warm-up calls). The CPU, memory, GPU, "
           "operating system, Python, all library versions and thread counts are reported and saved in the timing log. The "
           "86-fold claim came from an unequal setup and has been removed. Under the new protocol LightGBM trains 19x faster "
           "than LSTM and 27x faster than GRU on the CPU, and 2.8x faster than GRU on the GPU.",
           "Sections 2.7, 3.6; Table 7; results/stage6/"),
    "D3": ("We agree. No edge device was tested, so the deployment claim has been removed. We now report only measured "
           "laptop latency and model size, and state the lack of an edge test as a limitation.",
           "Sections 3.6, 3.11"),
    "D4": ("Actual-versus-predicted plots now cover four models over one test week (Figure 2(a)) and all test hours for "
           "LightGBM and GRU (Figure 2(b)). Residual distributions are shown for all eight learned models (Figure 3). "
           "Errors are also broken down into low, mid and peak load regimes (Table 5).",
           "Section 3.2; Figures 2, 3; Table 5"),
    "D5": ("We added a rolling-origin evaluation over twelve quarterly folds (2008Q1-2010Q4), retraining all models before "
           "each fold. Errors vary by season for every model, but LightGBM had the lowest mean MAE (0.338 kW) and won 8 of "
           "12 folds. CatBoost won two winter folds and GRU two summer folds. Occupancy data are not available in this "
           "dataset; this is stated as a limitation.",
           "Sections 2.6, 3.3; Figure 4"),
    "D6": ("We added exact tree SHAP for LightGBM, permutation importance for LightGBM and GRU, and feature ablation for both. "
           "Current intensity, hour of day, sub-meter 3 and the load history dominate. We explain why intensity is redundant "
           "with the load history.",
           "Sections 2.7, 3.5, 3.7; Figures 7, 8; Table 6"),
    "D7": ("All code is now organised as one script per stage and is released at https://github.com/ahamril2265/Paper_Project. It includes "
           "the leakage-free preprocessing, Optuna search spaces and best hyperparameters, seeds (sampler 0; final fits 0-2), "
           "exact timestamps of every split, saved test predictions, and a standalone Diebold-Mariano script.",
           "Data availability; README"),
    "D8": ("The literature review now covers recent gradient-boosting, hybrid CNN-LSTM, Transformer and peak-aware loss "
           "studies (2019-2026). Table 9 compares datasets, resolution, protocol and results, with notes on why the "
           "numbers are not directly comparable.",
           "Sections 1, 3.9; Table 9"),
    "D9": ("The reference list now has 34 entries, most of them journal articles from 2019-2026, with DOIs wherever one "
           "exists. The two NeurIPS papers (LightGBM, CatBoost) have no DOI and are cited with their proceedings URL; TCN and PatchTST carry arXiv DOIs. All 34 were checked against Crossref, DataCite or the publisher page.",
           "References"),
    "D10": ("[TODO: author to supply biography, e-mail, ORCID, Scopus, Google Scholar and WoS links, and photograph.]",
            "Author biography"),
    "E1": ("We agree that one household limits generality. We added a second dataset: the cleaned REFIT electrical load "
           "measurements, Houses 1-5 (United Kingdom, 2013-2015), chosen before any result was seen. Each house went "
           "through the same leakage-free protocol, 50-trial tuning of every model, three seeds and Diebold-Mariano tests, "
           "at 1 and 24 hours ahead. One hour ahead a tree ensemble was the most accurate standard model in all five houses "
           "and LightGBM was never significantly worse than the best, although in three houses one deep network was "
           "statistically tied; at 24 hours most differences were not significant. The median-quantile LightGBM again had "
           "the lowest overall MAE but a higher peak MAE. The remaining limits of this extension are stated in Section 3.11. "
           "Within the original house we also added three robustness checks (rolling origin, data scaling, resolution). "
           "The original dataset covers almost four years (Dec 2006-Nov 2010), not two; the full 2,075,259-row file is now used.",
           "Sections 2.1, 3.3, 3.7, 3.11; Table 8"),
    "E2": ("Thank you; this was a real leak in the original version. The series is now split chronologically before any "
           "imputation, gaps are forward-filled causally inside each split using only earlier values, scalers are fitted on "
           "training rows only, and imputed hours are never used as targets.",
           "Section 2.2; Figure 1"),
    "E3": ("We repeated the one-step task at 15-minute, 30-minute and 60-minute resolution. LightGBM remained the best of "
           "the three tested models at every resolution, with 23-25% skill over the naive forecast.",
           "Sections 2.6, 3.3; Table 4"),
    "E4": ("Windows of 12, 24, 48 and 168 h were compared on validation data; 24 h was best for LSTM and within 0.002 kW "
           "of the best for LightGBM, and 168 h was worst for both. Day of week, month (sine/cosine), weekend and French "
           "holiday features were added. Ablation shows the added calendar features change MAE by less than the seed "
           "spread, while hour of day matters.",
           "Sections 2.2, 3.5; Table 6"),
    "E5": ("All multi-panel figures are now cited by panel: Figure 2(a)/2(b), Figure 6(a)/6(b) and Figure 7(a)/7(b), and each panel is described "
           "in the text. Every figure and table is cited before it appears.",
           "Sections 3.2, 3.4"),
    "E6": ("Ablation removes each sub-meter separately. Removing sub-meter 3 (water heater and air conditioner) raised "
           "MAE by 0.017 kW for LightGBM and 0.006 kW for GRU; sub-meters 1 and 2 had small or no effects. SHAP and "
           "permutation importance agree.",
           "Section 3.5; Table 6; Figures 7, 8"),
    "E7": ("Horizons of 1, 3, 6 and 24 h are now evaluated with Diebold-Mariano tests (Table 3). LightGBM's advantage is "
           "significant at 1 h only; from 3 h, boosting and recurrent networks are statistically tied.",
           "Section 3.2; Table 3"),
    "F1": ("The manuscript is now built on the latest IJ-AI Word template (A4, Times New Roman 10 pt, IMRaD sections, IEEE "
           "references in 8 pt, Article Info box, CRediT table, mandatory funding, conflict-of-interest and data-availability "
           "statements, biography table with profile icons). It is 11 pages, within the 12-page limit, and all figures use "
           "line styles, markers or hatching in addition to colour.", "Whole manuscript"),
    "F2": ("The comparison now has ten models: naive, seasonal naive, random forest, LightGBM, XGBoost, CatBoost, GRU, "
           "LSTM, TCN and a PatchTST-style Transformer.", "Section 2.3; Tables 1-3"),
    "F3": ("Every learned model now receives the same budget: 50 Optuna TPE trials (sampler seed 0) on validation MAE, "
           "followed by refits with three seeds.", "Section 2.4; Table 1"),
    "F4": ("For tree models the representation (flat 24-hour window or compact lag features) was made a tuned "
           "hyperparameter. Optuna chose the flat window for LightGBM and lag features for XGBoost, CatBoost and random "
           "forest. Recurrent, convolutional and Transformer models receive the sequence directly.",
           "Sections 2.2, 2.4; Table 1"),
    "F5": ("We added WAPE, peak MAE, peak bias and regime-wise bias. We use WAPE instead of MAPE because MAPE is unstable "
           "when hourly load approaches zero.", "Section 2.6; Tables 2, 5"),
    "F6": ("See D1. Quantile, asymmetric, peak-weighted and hybrid objectives were tested. Asymmetric and peak-weighted "
           "losses reduce peak MAE and peak bias (GRU α = 4: peak bias −0.094 kW vs −0.395 kW) at a measured cost in "
           "overall MAE.", "Section 3.4; Table 5; Figure 6"),
    "F7": ("We retrained LightGBM, LSTM and the Transformer on 25%, 50%, 75% and 100% of the data. The LSTM improves more "
           "with data, narrowing the gap from 0.035 to 0.018 kW, then plateaus; LightGBM stays ahead at every size.",
           "Section 3.3; Figure 5"),
}


def parse_comments():
    txt = (REV / "reviewer_comments_ijai.md").read_text(encoding="utf-8")
    out = {"Editor": " ".join(txt.split("## Editor's general guidance")[1].split("## Reviewer D")[0].split())}
    for m in re.finditer(r"^([DEF]\d+)\. (.*?)(?=^\s*[DEF]\d+\. |^## |\Z)", txt, re.S | re.M):
        out[m.group(1)] = " ".join(m.group(2).split())
    return out


def main():
    C = parse_comments()
    assert set(C) == set(R), set(C) ^ set(R)
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for a in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, a, Cm(1.8))
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    doc.add_heading("Response to reviewers", level=1)
    doc.add_paragraph("Manuscript: Peak-Aware Gradient Boosting and Deep Learning for Household Load Forecasting "
                      "(revised from \"Gradient Boosting Versus Deep Learning for Household Electricity Load Forecasting\").")
    doc.add_paragraph("The author thanks the editor and reviewers. All experiments were rerun from scratch on the full "
                      "dataset with a leakage-free pipeline; every number in the revision comes from saved outputs of "
                      "that code. Section, table and figure numbers refer to the revised manuscript.")
    t = doc.add_table(rows=1, cols=4); t.style = "Table Grid"
    for j, h in enumerate(["No.", "Comment (verbatim)", "Response", "Where changed"]):
        t.rows[0].cells[j].text = h; t.rows[0].cells[j].paragraphs[0].runs[0].bold = True
    for k in ["Editor"] + [f"D{i}" for i in range(1, 11)] + [f"E{i}" for i in range(1, 8)] + [f"F{i}" for i in range(1, 8)]:
        row = t.add_row().cells
        row[0].text, row[1].text, row[2].text, row[3].text = k, C[k], R[k][0], R[k][1]
    for row in t.rows:
        for w, c in zip((Cm(1.3), Cm(9.5), Cm(11.5), Cm(3.5)), row.cells):
            c.width = w
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.save(REV / "Response_to_Reviewers.docx")
    print("wrote Response_to_Reviewers.docx with", len(t.rows) - 1, "rows")


if __name__ == "__main__":
    main()
