"""RMSE_VA and Codabench primary score (mean of 1 - RMSE/sqrt(128))."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SQRT_128 = math.sqrt(128)


def rmse_va(pred_v: Iterable[float], pred_a: Iterable[float], gold_v: Iterable[float], gold_a: Iterable[float]) -> float:
    pv = np.asarray(list(pred_v), dtype=float)
    pa = np.asarray(list(pred_a), dtype=float)
    gv = np.asarray(list(gold_v), dtype=float)
    ga = np.asarray(list(gold_a), dtype=float)
    n = len(gv)
    if n == 0:
        raise ValueError("empty")
    return float(np.sqrt(np.mean((pv - gv) ** 2 + (pa - ga) ** 2)))


def score_d(rmse: float) -> float:
    return 1.0 - rmse / SQRT_128


def primary_score(rmses: dict[str, float]) -> float:
    return float(np.mean([score_d(r) for r in rmses.values()]))


def mean_rmse(rmses: dict[str, float]) -> float:
    return float(np.mean(list(rmses.values())))


def per_dataset_rmse(df: pd.DataFrame, pred_v_col="pred_V", pred_a_col="pred_A") -> dict[str, float]:
    out = {}
    for ds, g in df.groupby("dataset"):
        out[ds] = rmse_va(g[pred_v_col], g[pred_a_col], g["V"], g["A"])
    return out


def summary_from_df(df: pd.DataFrame, pred_v_col="pred_V", pred_a_col="pred_A") -> dict:
    rmses = per_dataset_rmse(df, pred_v_col, pred_a_col)
    return {
        "per_dataset_rmse": rmses,
        "mean_rmse": mean_rmse(rmses),
        "primary": primary_score(rmses),
    }


def load_official_eval(repo_root: Path):
    path = repo_root / "data" / "DimABSA2026" / "evaluation_script" / "metrics_subtask_1_2_3.py"
    spec = importlib.util.spec_from_file_location("official_metrics", path)
    mod = importlib.util.module_from_spec(spec)
    # official file parses argparse at import; inject dummy argv
    import sys

    old = sys.argv
    sys.argv = ["metrics_subtask_1_2_3.py", "-t", "1", "-p", "x", "-g", "y"]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = old
    return mod


def official_rmse_va(repo_root: Path, gold_path: Path, pred_path: Path) -> float:
    mod = load_official_eval(repo_root)
    gold = mod.read_jsonl_file(str(gold_path), task=1, data_type="gold")
    pred = mod.read_jsonl_file(str(pred_path), task=1, data_type="pred")
    res = mod.evaluate_predictions_task1(gold, pred, is_norm=False)
    return float(res["RMSE_VA"])
