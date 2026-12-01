"""Strict checks of pred_*.jsonl against stripped test inputs."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .data import DATASETS, dataset_key, stripped_test_path

VA_RE = re.compile(r"^\d\.\d{2}#\d\.\d{2}$")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def validate_one(pred_path: Path, test_path: Path) -> list[str]:
    errs = []
    preds = load_jsonl(pred_path)
    tests = load_jsonl(test_path)
    if len(preds) != len(tests):
        errs.append(f"{pred_path.name}: n_pred={len(preds)} n_test={len(tests)}")
    pred_ids = [r["ID"] for r in preds]
    test_ids = [r["ID"] for r in tests]
    if pred_ids != test_ids:
        errs.append(f"{pred_path.name}: ID set/order mismatch")
    for p, t in zip(preds, tests):
        aspects_p = [x["Aspect"] for x in p["Aspect_VA"]]
        aspects_t = t["Aspect"]
        if aspects_p != aspects_t:
            errs.append(f"{pred_path.name} {p['ID']}: aspect mismatch {aspects_p} vs {aspects_t}")
            break
        for item in p["Aspect_VA"]:
            va = item["VA"]
            if not VA_RE.match(va):
                errs.append(f"{p['ID']} bad VA {va}")
                break
            v, a = map(float, va.split("#"))
            if not (1.0 <= v <= 9.0 and 1.0 <= a <= 9.0):
                errs.append(f"{p['ID']} out of range {va}")
                break
    return errs


def validate_dir(repo_root: Path, pred_dir: Path) -> None:
    errors = []
    for lang, domain in DATASETS:
        key = dataset_key(lang, domain)
        pred = pred_dir / f"pred_{key}.jsonl"
        test = stripped_test_path(repo_root, lang, domain)
        if not pred.exists():
            errors.append(f"missing {pred}")
            continue
        errors.extend(validate_one(pred, test))
    extra = {p.name for p in pred_dir.glob("pred_*.jsonl")} - {
        f"pred_{dataset_key(l, d)}.jsonl" for l, d in DATASETS
    }
    if extra:
        errors.append(f"unknown files {extra}")
    if errors:
        raise SystemExit("\n".join(errors[:30]))
    print("submission OK:", pred_dir)
