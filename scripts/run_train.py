#!/usr/bin/env python3
"""Train shared / prefix / language-group / per-dataset XLM-R, then ensemble + calibrate."""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import DATASETS, dataset_key, default_root, load_split, load_test_inputs
from src.metrics import summary_from_df
from src.predict import write_submission
from src.train import load_trained, predict_df, train_model
from src.validate_submission import validate_dir

GROUPS = {
    "eng": ["eng_restaurant", "eng_laptop"],
    "zho": ["zho_restaurant", "zho_laptop", "zho_finance"],
    "jpn": ["jpn_hotel", "jpn_finance"],
    "cyr": ["rus_restaurant", "ukr_restaurant", "tat_restaurant"],
}


def log_exp(name, stats, extra=None):
    path = ROOT / "EXPERIMENTS.md"
    line = f"| {name} | {stats['primary']:.4f} | {stats['mean_rmse']:.4f} | {json.dumps({k: round(v,4) for k,v in stats['per_dataset_rmse'].items()})} |\n"
    if not path.exists():
        path.write_text("# Experiments\n\n| run | primary | mean_rmse | per_dataset |\n|---|---|---|---|\n")
    with path.open("a") as f:
        f.write(line)
    (ROOT / "outputs" / "runs").mkdir(parents=True, exist_ok=True)
    payload = {"name": name, **stats, **(extra or {})}
    (ROOT / "outputs" / "runs" / f"{name}.json").write_text(json.dumps(payload, indent=2, default=float))
    print(name, stats["primary"], stats["mean_rmse"])


def fit_linear_cal(dev: pd.DataFrame) -> dict:
    cal = {}
    for ds, g in dev.groupby("dataset"):
        cal[ds] = {}
        for src, gold in [("pred_V", "V"), ("pred_A", "A")]:
            x = g[src].values.astype(float)
            y = g[gold].values.astype(float)
            a, b = np.polyfit(x, y, 1)
            cal[ds][src] = (float(a), float(b))
    return cal


def apply_cal(df: pd.DataFrame, cal: dict) -> pd.DataFrame:
    out = df.copy()
    pv, pa = [], []
    for row in out.itertuples():
        av, bv = cal[row.dataset]["pred_V"]
        aa, ba = cal[row.dataset]["pred_A"]
        pv.append(np.clip(av * row.pred_V + bv, 1, 9))
        pa.append(np.clip(aa * row.pred_A + ba, 1, 9))
    out["pred_V"] = pv
    out["pred_A"] = pa
    return out


def eval_ckpt(ckpt: Path, df: pd.DataFrame, use_prefix: bool, batch: int):
    m, t, b, devc = load_trained(ckpt)
    return predict_df(m, t, df, use_prefix, batch, b["max_length"], devc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--stage",
        default="all",
        choices=["all", "shared_noprefix", "shared_prefix", "groups", "per", "ensemble"],
    )
    args = p.parse_args()
    gh = default_root(ROOT)
    train = load_split(gh, "train")
    dev = load_split(gh, "dev")
    if args.quick:
        train = pd.concat([g.head(64) for _, g in train.groupby("dataset")])
        epochs = 1
    else:
        epochs = args.epochs
    ckpt_root = ROOT / "outputs" / "ckpt"
    stage = args.stage
    batch = args.batch

    if stage in ("all", "shared_noprefix"):
        best = train_model(train, dev, ckpt_root / "shared_noprefix", use_prefix=False, epochs=epochs, batch_size=batch, seed=42)
        d1 = eval_ckpt(ckpt_root / "shared_noprefix" / "best.pt", dev, False, batch)
        log_exp("shared_xlmr_noprefix", summary_from_df(d1), extra=best)

    if stage in ("all", "shared_prefix"):
        best = train_model(train, dev, ckpt_root / "shared_prefix", use_prefix=True, epochs=epochs, batch_size=batch, seed=42)
        d2 = eval_ckpt(ckpt_root / "shared_prefix" / "best.pt", dev, True, batch)
        log_exp("shared_xlmr_prefix", summary_from_df(d2), extra=best)

    if stage in ("all", "groups") and not args.quick:
        parts = []
        for gname, dsets in GROUPS.items():
            tr = train[train["dataset"].isin(dsets)]
            dv = dev[dev["dataset"].isin(dsets)]
            train_model(tr, dv, ckpt_root / f"group_{gname}", use_prefix=True, epochs=epochs, batch_size=batch, seed=42)
            parts.append(eval_ckpt(ckpt_root / f"group_{gname}" / "best.pt", dv, True, batch))
        log_exp("language_groups_prefix", summary_from_df(pd.concat(parts, ignore_index=True)))

    if stage in ("all", "per"):
        parts = []
        datasets = [dataset_key(l, d) for l, d in DATASETS]
        if args.quick:
            datasets = datasets[:2]
        for ds in datasets:
            tr = train[train["dataset"] == ds]
            dv = dev[dev["dataset"] == ds]
            train_model(tr, dv, ckpt_root / f"per_{ds}", use_prefix=False, epochs=max(2, epochs - 1), batch_size=batch, seed=42)
            parts.append(eval_ckpt(ckpt_root / f"per_{ds}" / "best.pt", dv, False, batch))
        d4 = pd.concat(parts, ignore_index=True)
        if set(d4["dataset"].unique()) == set(dev["dataset"].unique()):
            log_exp("per_dataset_xlmr", summary_from_df(d4))

    if stage in ("all", "ensemble"):
        pref_stats = json.loads((ROOT / "outputs" / "runs" / "shared_xlmr_prefix.json").read_text())
        nop_stats = json.loads((ROOT / "outputs" / "runs" / "shared_xlmr_noprefix.json").read_text())
        use_pref = pref_stats["primary"] >= nop_stats["primary"]
        tag = "shared_prefix" if use_pref else "shared_noprefix"
        ens_ckpts = [ckpt_root / tag / "best.pt"]
        for seed in [43, 44]:
            od = ckpt_root / f"{tag}_s{seed}"
            train_model(train, dev, od, use_prefix=use_pref, epochs=epochs, batch_size=batch, seed=seed)
            ens_ckpts.append(od / "best.pt")

        def avg_predict(df):
            acc = None
            for ck in ens_ckpts:
                m, t, b, devc = load_trained(ck)
                pr = predict_df(m, t, df, use_pref, batch, b["max_length"], devc)
                arr = pr[["pred_V", "pred_A"]].values
                acc = arr if acc is None else acc + arr
            acc = acc / len(ens_ckpts)
            out = df.copy()
            out["pred_V"] = np.clip(acc[:, 0], 1, 9)
            out["pred_A"] = np.clip(acc[:, 1], 1, 9)
            return out

        dens = avg_predict(dev)
        log_exp("ensemble_3seed", summary_from_df(dens))
        cal = fit_linear_cal(dens)
        dcal = apply_cal(dens, cal)
        log_exp("ensemble_calibrated", summary_from_df(dcal))
        (ckpt_root / "cal.json").write_text(json.dumps(cal))
        dens.to_csv(ckpt_root / "dev_ensemble.csv", index=False)

        test = load_test_inputs(ROOT, gh)
        test_pred = apply_cal(avg_predict(test), cal)
        pred_dir = ROOT / "outputs" / "preds" / "final" / "subtask_1"
        write_submission(test_pred, pred_dir)
        validate_dir(ROOT, pred_dir)
        zip_path = ROOT / "outputs" / "preds" / "final_submission.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for pth in pred_dir.glob("*.jsonl"):
                z.write(pth, arcname=f"subtask_1/{pth.name}")
        print("final zip", zip_path)


if __name__ == "__main__":
    main()
