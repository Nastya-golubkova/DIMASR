"""Load DimABSA Subtask-1 JSONL into flat (sentence, aspect) rows."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

DATASETS = [
    ("eng", "restaurant"),
    ("eng", "laptop"),
    ("jpn", "hotel"),
    ("jpn", "finance"),
    ("rus", "restaurant"),
    ("tat", "restaurant"),
    ("ukr", "restaurant"),
    ("zho", "restaurant"),
    ("zho", "laptop"),
    ("zho", "finance"),
]

NULL_ASPECTS = {"null", "none", ""}


def dataset_key(lang: str, domain: str) -> str:
    return f"{lang}_{domain}"


def default_root(repo_root: Optional[Path] = None) -> Path:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[1]
    return repo_root / "data" / "DimABSA2026" / "task-dataset" / "track_a" / "subtask_1"


def _lang_dir(root: Path, lang: str) -> Path:
    return root / lang


def train_path(root: Path, lang: str, domain: str) -> Path:
    d = _lang_dir(root, lang)
    task1 = d / f"{lang}_{domain}_train_task1.jsonl"
    if task1.exists():
        return task1
    return d / f"{lang}_{domain}_train_alltasks.jsonl"


def dev_path(root: Path, lang: str, domain: str) -> Path:
    return _lang_dir(root, lang) / f"{lang}_{domain}_dev_task1.jsonl"


def github_test_path(root: Path, lang: str, domain: str) -> Path:
    return _lang_dir(root, lang) / f"{lang}_{domain}_test_task1.jsonl"


def stripped_test_path(repo_root: Path, lang: str, domain: str) -> Path:
    """Prefer Codabench zip extract; else locally stripped GitHub test (no labels)."""
    candidates = [
        repo_root / "data" / "public" / "subtask_1" / "test" / lang / f"{lang}_{domain}_test_task1.jsonl",
        repo_root / "data" / "public" / "subtask_1" / lang / f"{lang}_{domain}_test_task1.jsonl",
        repo_root / "data" / "stripped_test" / f"{lang}_{domain}_test.jsonl",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[-1]


def parse_va(va: str) -> tuple[float, float]:
    v_s, a_s = va.split("#")
    return float(v_s), float(a_s)


def _aspect_items(obj: dict[str, Any]) -> list[dict[str, Any]]:
    if "Aspect_VA" in obj and obj["Aspect_VA"]:
        return obj["Aspect_VA"]
    if "Quadruplet" in obj and obj["Quadruplet"]:
        return obj["Quadruplet"]
    if "Aspect" in obj:
        aspects = obj["Aspect"]
        return [{"Aspect": a} for a in aspects]
    return []


def is_null_aspect(aspect: str) -> bool:
    return str(aspect).strip().lower() in NULL_ASPECTS


def load_jsonl_flat(
    path: Path,
    lang: str,
    domain: str,
    split: str,
    drop_null: bool = True,
    labelled: Optional[bool] = None,
) -> pd.DataFrame:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items = _aspect_items(obj)
            for idx, item in enumerate(items):
                aspect = item.get("Aspect", "")
                if drop_null and is_null_aspect(aspect):
                    continue
                rec = {
                    "dataset": dataset_key(lang, domain),
                    "lang": lang,
                    "domain": domain,
                    "split": split,
                    "ID": obj["ID"],
                    "Text": obj.get("Text", ""),
                    "aspect_idx": idx,
                    "Aspect": aspect,
                }
                va = item.get("VA")
                use_labels = labelled if labelled is not None else va is not None
                if use_labels and va:
                    v, a = parse_va(va)
                    if not (1.0 <= v <= 9.0 and 1.0 <= a <= 9.0):
                        continue
                    rec["V"] = v
                    rec["A"] = a
                elif use_labels:
                    continue
                rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No rows from {path}")
    assert df["Text"].str.len().min() > 0
    assert df["Aspect"].str.len().min() > 0
    if "V" in df.columns:
        assert df["V"].between(1, 9).all(), path
        assert df["A"].between(1, 9).all(), path
    return df


def load_split(root: Path, split: str, labelled: bool = True) -> pd.DataFrame:
    frames = []
    for lang, domain in DATASETS:
        if split == "train":
            p = train_path(root, lang, domain)
        elif split == "dev":
            p = dev_path(root, lang, domain)
        else:
            raise ValueError(split)
        frames.append(load_jsonl_flat(p, lang, domain, split, labelled=labelled))
    return pd.concat(frames, ignore_index=True)


def load_test_inputs(repo_root: Path, github_root: Path) -> pd.DataFrame:
    ensure_stripped_tests(repo_root, github_root)
    frames = []
    for lang, domain in DATASETS:
        p = stripped_test_path(repo_root, lang, domain)
        frames.append(load_jsonl_flat(p, lang, domain, "test", labelled=False))
    return pd.concat(frames, ignore_index=True)


def ensure_stripped_tests(repo_root: Path, github_root: Path) -> None:
    """Write ID/Text/Aspect only from GitHub test files; never persist VA."""
    out_dir = repo_root / "data" / "stripped_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang, domain in DATASETS:
        dest = out_dir / f"{lang}_{domain}_test.jsonl"
        if dest.exists():
            continue
        src = github_test_path(github_root, lang, domain)
        with src.open(encoding="utf-8") as fin, dest.open("w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                items = _aspect_items(obj)
                aspects = [it["Aspect"] for it in items if not is_null_aspect(it.get("Aspect", ""))]
                rec = {"ID": obj["ID"], "Text": obj["Text"], "Aspect": aspects}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")


def locate_in_text(text: str, aspect: str) -> bool:
    if aspect.lower() in text.lower():
        return True
    return aspect.replace(" ", "") in text.replace(" ", "")


def inventory(root: Path) -> pd.DataFrame:
    rows = []
    for lang, domain in DATASETS:
        tr = train_path(root, lang, domain)
        dv = dev_path(root, lang, domain)
        te = github_test_path(root, lang, domain)
        rows.append(
            {
                "dataset": dataset_key(lang, domain),
                "train_file": tr.name,
                "train_exists": tr.exists(),
                "dev_file": dv.name,
                "dev_exists": dv.exists(),
                "github_test": te.name,
            }
        )
    return pd.DataFrame(rows)
