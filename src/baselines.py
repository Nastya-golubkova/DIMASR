"""Per-dataset mean predictor and char n-gram + Ridge."""
from __future__ import annotations

import numpy as np
import pandas as pd


def pair_text(df: pd.DataFrame) -> list[str]:
    return (df["Aspect"].astype(str) + " [SEP] " + df["Text"].astype(str)).tolist()


def mean_predictor_fit(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    means = {}
    for ds, g in train.groupby("dataset"):
        means[ds] = (float(g["V"].mean()), float(g["A"].mean()))
    return means


def mean_predictor_apply(df: pd.DataFrame, means: dict[str, tuple[float, float]]) -> pd.DataFrame:
    out = df.copy()
    vs, as_ = [], []
    for ds in out["dataset"]:
        v, a = means[ds]
        vs.append(v)
        as_.append(a)
    out["pred_V"] = vs
    out["pred_A"] = as_
    return out


def _char_ngrams(text: str, n_min=3, n_max=5):
    s = f"#{text.lower()}#"
    grams = []
    for n in range(n_min, n_max + 1):
        grams.extend(s[i : i + n] for i in range(len(s) - n + 1))
    return grams


def _hash_matrix(texts, dim=4096):
    x = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for g in _char_ngrams(t):
            x[i, hash(g) % dim] += 1.0
        n = np.linalg.norm(x[i])
        if n > 0:
            x[i] /= n
    return x


def ridge_per_dataset(train: pd.DataFrame, eval_df: pd.DataFrame, alpha: float = 1.0) -> pd.DataFrame:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import Ridge
        from sklearn.multioutput import MultiOutputRegressor

        use_sk = True
    except Exception:
        use_sk = False
    parts = []
    for ds in sorted(eval_df["dataset"].unique()):
        tr = train[train["dataset"] == ds]
        ev = eval_df[eval_df["dataset"] == ds].copy()
        y = tr[["V", "A"]].values
        if use_sk:
            vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=50000)
            x_tr = vec.fit_transform(pair_text(tr))
            x_ev = vec.transform(pair_text(ev))
            model = MultiOutputRegressor(Ridge(alpha=alpha))
            model.fit(x_tr, y)
            pred = model.predict(x_ev)
        else:
            x_tr = _hash_matrix(pair_text(tr))
            x_ev = _hash_matrix(pair_text(ev))
            xtx = x_tr.T @ x_tr + alpha * np.eye(x_tr.shape[1], dtype=np.float32)
            w = np.linalg.solve(xtx, x_tr.T @ y)
            pred = x_ev @ w
        ev["pred_V"] = pred[:, 0]
        ev["pred_A"] = pred[:, 1]
        parts.append(ev)
    return pd.concat(parts, ignore_index=True)
