"""Save the exact target timestamps of every split used in Stages 1-5 (reviewer D7).

Writes results/splits/targets_h{1,3,6,24}.csv with columns timestamp, set:
  tune_fit / tune_es   : Stages 1-3 (fit on train, early stopping on the last 15% of train targets)
  val                  : validation targets (model selection and tuning)
  final_fit / final_es : Stages 4-5 (refit on train+val, early stopping on the last 15%)
  test                 : test targets (Stages 4-5 only)
Imputed hours are never targets. Also writes split_bounds.json and the imputation audit.

Run from src/:  ../.venv/Scripts/python.exe save_splits.py
"""

import json

import numpy as np
import pandas as pd

from pipeline import RESULTS, Dataset
from stage4 import inner_split

OUT = RESULTS / "splits"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = Dataset()
    for h in [1, 3, 6, 24]:
        sets = {"tune_fit": d.targets("train", h, inner="fit"), "tune_es": d.targets("train", h, inner="es"),
                "val": d.targets("val", h)}
        sets["final_fit"], sets["final_es"] = inner_split(np.concatenate([d.targets("train", h), d.targets("val", h)]))
        sets["test"] = d.targets("test", h)
        rows = [(d.index[k], name) for name, j in sets.items() for k in j]
        pd.DataFrame(rows, columns=["timestamp", "set"]).to_csv(OUT / f"targets_h{h}.csv", index=False)
        print(h, {k: len(v) for k, v in sets.items()})
    bounds = {k: {"start": str(d.index[s]), "end": str(d.index[e - 1]), "rows": int(e - s)} for k, (s, e) in d.bounds.items()}
    (OUT / "split_bounds.json").write_text(json.dumps({"bounds": bounds, "audit": d.audit}, indent=2, default=str))


if __name__ == "__main__":
    main()
