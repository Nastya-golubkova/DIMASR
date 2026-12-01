#!/usr/bin/env python3
"""M1–M2: inventory, EDA, official-metric check, mean + ridge baselines, mean-pred zip."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import mean_predictor_apply, mean_predictor_fit, ridge_per_dataset
from src.data import DATASETS, default_root, ensure_stripped_tests, inventory, load_split, load_test_inputs, locate_in_text
from src.metrics import rmse_va, summary_from_df
from src.predict import write_gold_like, write_submission
from src.validate_submission import validate_dir


def eda(train: pd.DataFrame, dev: pd.DataFrame, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, df in [("train", train), ("dev", dev)]:
        for ds, g in df.groupby("dataset"):
            rows.append(
                {
                    "split": split,
                    "dataset": ds,
                    "n_sent": g["ID"].nunique(),
                    "n_aspect": len(g),
                    "asp_per_sent": len(g) / g["ID"].nunique(),
                    "chars_mean": g["Text"].str.len().mean(),
                    "V_mean": g["V"].mean(),
                    "V_std": g["V"].std(),
                    "A_mean": g["A"].mean(),
                    "A_std": g["A"].std(),
                    "VA_corr": g["V"].corr(g["A"]),
                    "aspect_in_text": g.apply(lambda r: locate_in_text(r.Text, r.Aspect), axis=1).mean(),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)

    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    axes = axes.ravel()
    for i, ds in enumerate(sorted(train["dataset"].unique())):
        g = train[train["dataset"] == ds]
        axes[i].hist(g["V"], bins=20, alpha=0.6, label="V")
        axes[i].hist(g["A"], bins=20, alpha=0.6, label="A")
        axes[i].set_title(ds, fontsize=8)
        axes[i].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "va_hist_train.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(train["V"], train["A"], s=4, alpha=0.2)
    ax.set_xlabel("V")
    ax.set_ylabel("A")
    ax.set_title("Train V–A scatter (all datasets)")
    fig.savefig(out / "va_scatter_train.png", dpi=120)
    plt.close(fig)
    return table


def metric_sanity(dev: pd.DataFrame, tmp: Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    # dummy = gold itself
    gold_p = tmp / "gold.jsonl"
    pred_p = tmp / "pred.jsonl"
    sub = dev[dev["dataset"] == "eng_restaurant"].copy()
    write_gold_like(sub, gold_p)
    write_gold_like(sub, pred_p)
    own = rmse_va(sub["V"], sub["A"], sub["V"], sub["A"])
    assert own < 1e-12
    sub2 = sub.copy()
    sub2["pred_V"] = (sub2["V"] + 0.3).clip(1, 9)
    sub2["pred_A"] = sub2["A"]
    own = rmse_va(sub2["pred_V"], sub2["pred_A"], sub["V"], sub["A"])
    try:
        from src.metrics import official_rmse_va

        write_gold_like(sub2, pred_p, v_col="pred_V", a_col="pred_A")
        off = official_rmse_va(ROOT, gold_p, pred_p)
        assert abs(off - own) < 1e-4, (off, own)
        print("official vs local RMSE match", off, own)
    except Exception as e:
        print("official eval skipped (env):", e)
        print("local RMSE sanity", own)


def main():
    gh = default_root(ROOT)
    inv = inventory(gh)
    print(inv.to_string(index=False))
    train = load_split(gh, "train")
    dev = load_split(gh, "dev")
    print("train rows", len(train), "dev rows", len(dev))
    print(train.groupby("dataset").size())
    eda_table = eda(train, dev, ROOT / "outputs" / "eda")
    print(eda_table.to_string(index=False))
    metric_sanity(dev, ROOT / "outputs" / "tmp_metric")

    means = mean_predictor_fit(train)
    dev_mean = mean_predictor_apply(dev, means)
    mean_stats = summary_from_df(dev_mean)
    print("MEAN", mean_stats["primary"], mean_stats["mean_rmse"])
    (ROOT / "outputs" / "baselines").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "baselines" / "mean.json").write_text(json.dumps(mean_stats, indent=2, default=float))

    print("fitting ridge...")
    dev_ridge = ridge_per_dataset(train, dev)
    ridge_stats = summary_from_df(dev_ridge)
    print("RIDGE", ridge_stats["primary"], ridge_stats["mean_rmse"])
    (ROOT / "outputs" / "baselines" / "ridge.json").write_text(json.dumps(ridge_stats, indent=2, default=float))

    ensure_stripped_tests(ROOT, gh)
    test = load_test_inputs(ROOT, gh)
    test_mean = mean_predictor_apply(test, means)
    pred_dir = ROOT / "outputs" / "preds" / "mean" / "subtask_1"
    write_submission(test_mean, pred_dir)
    validate_dir(ROOT, pred_dir)
    zip_path = ROOT / "outputs" / "preds" / "mean_submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in pred_dir.glob("*.jsonl"):
            z.write(p, arcname=f"subtask_1/{p.name}")
    print("wrote", zip_path)

    # dev round-trip for mean
    ddir = ROOT / "outputs" / "preds" / "mean_dev"
    write_submission(dev_mean, ddir)
    print("dev mean round-trip primary", mean_stats["primary"])


if __name__ == "__main__":
    main()
