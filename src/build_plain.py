"""Plain manuscript (no journal template): revision/Manuscript_Plain.docx from revision/manuscript_source.md.

Same text, tables, figures and references as build_manuscript.py (tables computed from result files there);
only the layout differs: blank A4 document, Times New Roman, no journal header/footer, article-info box,
CRediT table or biography. Run from src/:  ../.venv/Scripts/python.exe build_plain.py
"""

import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

import build_manuscript as bm

AUTHOR = "Ahamed Rilwan Mohaaideen"
AFFIL = ("Department of Electrical and Electronics Engineering (student contribution), "
         "Kumaraguru College of Technology, Coimbatore, India")
CONTRIB = (f"{AUTHOR}: conceptualization, methodology, software, validation, formal analysis, investigation, "
           "data curation, writing - original draft, writing - review and editing, visualization. "
           "[TODO: confirm resources, supervision, project administration and funding acquisition.]")
SKIP = {"This journal uses the Contributor Roles Taxonomy", "{{BIO}}", "## BIOGRAPHIES OF AUTHORS"}


def main():
    bm.fig_pipeline()
    refs = bm.load(bm.REV / "references.json")
    cr = bm.load(bm.REV / "template" / "crossref_authors.json")
    src = (bm.REV / "manuscript_source.md").read_text(encoding="utf-8")
    T = bm.load(bm.S4 / "test_metrics.json")
    tables = {"stage2": bm.t_stage2(), "test_h1": bm.t_test_h1(T), "horizons": bm.t_horizons(T),
              "resolution": bm.t_resolution(), "peak": bm.t_peak(T), "ablation": bm.t_ablation(),
              "timing": bm.t_timing(), "literature": bm.t_literature(T), "refit": bm.t_refit()}
    order = []

    def number(text):
        def rep(mo):
            keys = [k.strip().lstrip("@") for k in mo.group(1).split(";")]
            for k in keys:
                if k not in refs:
                    raise KeyError(k)
                if k not in order:
                    order.append(k)
            return ", ".join(f"[{n}]" for n in sorted(order.index(k) + 1 for k in keys))
        return re.sub(r"\[(@[^\]]+)\]", rep, text)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.5))
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(bm.qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after = Pt(4); st.paragraph_format.line_spacing = 1.15

    def par(text="", bold=False, size=None, align=None, after=None):
        q = doc.add_paragraph()
        if text:
            if bold:
                r = q.add_run(text); r.bold = True
                if size:
                    r.font.size = Pt(size)
            else:
                bm.add_runs(q, text)
        if align is not None:
            q.alignment = align
        if after is not None:
            q.paragraph_format.space_after = Pt(after)
        return q

    lines = src.splitlines()
    title = lines[0][2:].strip()
    par(title, bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    par(AUTHOR, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
    par(AFFIL, align=WD_ALIGN_PARAGRAPH.CENTER, after=12).runs[0].italic = True
    abstract = src.split("## Abstract")[1].split("**Keywords:**")[0].strip()
    par("Abstract", bold=True, after=2)
    par(abstract).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    kw = src.split("**Keywords:**")[1].split("\n")[0].strip()
    q = par(); q.add_run("Keywords: ").bold = True; q.add_run(kw)

    for ln in src[src.index("## 1. INTRODUCTION"):].splitlines():
        ln = ln.rstrip()
        if not ln or any(ln.startswith(s) for s in SKIP):
            continue
        if ln.startswith("### "):
            h = par(ln[4:], bold=True); h.paragraph_format.space_before = Pt(6); h.paragraph_format.keep_with_next = True
        elif ln.startswith("## "):
            h = par(ln[3:], bold=True, size=12); h.paragraph_format.space_before = Pt(12)
            h.paragraph_format.keep_with_next = True
        elif ln.startswith("!["):
            cap, key = re.match(r"!\[(.*)\]\((\w+)\)", ln).groups()
            q = par(align=WD_ALIGN_PARAGRAPH.CENTER); q.paragraph_format.keep_with_next = True
            width = {"FIG_PIPELINE": 13, "FIG_AVP": 16, "FIG_PEAK": 16, "FIG_SHAP": 16, "FIG_RESID": 12.5,
                     "FIG_ROLLING": 13, "FIG_SCALING": 9, "FIG_PERM": 10.5}[key]
            q.add_run().add_picture(str(bm.FIG / bm.FIGS[key]), width=Cm(width))
            q = par(number(cap), align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
            for r in q.runs:
                r.font.size = Pt(10)
        elif ln.startswith("{{TABLE:"):
            cap, head, rows = tables[ln[8:-2]]
            q = par(number(cap), align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
            q.paragraph_format.keep_with_next = True; q.paragraph_format.space_before = Pt(6)
            for r in q.runs:
                r.font.size = Pt(10)
            t = doc.add_table(rows=1 + len(rows), cols=len(head)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for j, h in enumerate(head):
                t.rows[0].cells[j].text = h; t.rows[0].cells[j].paragraphs[0].runs[0].bold = True
            for i, row in enumerate(rows, 1):
                for j, v in enumerate(row):
                    t.rows[i].cells[j].text = number(v)
            for row in t.rows:
                for cc in row.cells:
                    for pp in cc.paragraphs:
                        pp.paragraph_format.space_after = Pt(0); pp.paragraph_format.line_spacing = 1.0
                        for rr in pp.runs:
                            rr.font.size = Pt(9)
            bm.table_rules(t)
            t.autofit = False
            w = [max(len(str(x)) for x in [head[j]] + [r[j] for r in rows]) for j in range(len(head))]
            w = [min(max(L, 6), 30) for L in w]
            if head[0] == "Study":
                w = [26, 30, 22, 14, 14, 44]
            if head[0] == "House":
                w = [8, 9, 8, 10, 15, 16, 11, 8, 13]
            for row in t.rows:
                for j, cc in enumerate(row.cells):
                    cc.width = Cm(16.0 * w[j] / sum(w))
            par(after=4)
        elif ln == "{{REFERENCES}}":
            for n, k in enumerate(order, 1):
                q = par(f"[{n}] {bm.ref_text(k, refs[k], cr)}", after=2)
                q.paragraph_format.left_indent = Cm(0.8); q.paragraph_format.first_line_indent = Cm(-0.8)
                for r in q.runs:
                    r.font.size = Pt(10)
        elif ln == "{{CREDIT}}":
            par(CONTRIB).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif ln.startswith("- "):
            q = par("–\t" + number(ln[2:]))
            q.paragraph_format.left_indent = Cm(0.6); q.paragraph_format.first_line_indent = Cm(-0.6)
        else:
            par(number(ln)).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    out = bm.REV / "Manuscript_Plain.docx"
    doc.save(out)
    print("wrote", out, "| references cited:", len(order))


if __name__ == "__main__":
    main()
