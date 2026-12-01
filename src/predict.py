"""Format predictions and write Codabench jsonl."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATASETS, dataset_key


def clip_va(v, a):
    return float(np.clip(v, 1.0, 9.0)), float(np.clip(a, 1.0, 9.0))


def format_va(v: float, a: float) -> str:
    v, a = clip_va(v, a)
    return f"{v:.2f}#{a:.2f}"


def grouped_records(df: pd.DataFrame) -> list[dict]:
    recs = []
    for (ds, sid), g in df.groupby(["dataset", "ID"], sort=False):
        g = g.sort_values("aspect_idx")
        recs.append(
            {
                "dataset": ds,
                "ID": sid,
                "Aspect_VA": [
                    {"Aspect": row.Aspect, "VA": format_va(row.pred_V, row.pred_A)}
                    for row in g.itertuples()
                ],
            }
        )
    return recs


def write_submission(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    recs = grouped_records(df)
    by_ds: dict[str, list] = {}
    for r in recs:
        by_ds.setdefault(r["dataset"], []).append({"ID": r["ID"], "Aspect_VA": r["Aspect_VA"]})
    for lang, domain in DATASETS:
        key = dataset_key(lang, domain)
        p = out_dir / f"pred_{key}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for obj in by_ds[key]:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        paths.append(p)
    return paths


def write_gold_like(df: pd.DataFrame, path: Path, v_col="V", a_col="A") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = df.copy()
    tmp["pred_V"] = tmp[v_col]
    tmp["pred_A"] = tmp[a_col]
    recs = grouped_records(tmp)
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps({"ID": r["ID"], "Aspect_VA": r["Aspect_VA"]}, ensure_ascii=False) + "\n")
    return path
