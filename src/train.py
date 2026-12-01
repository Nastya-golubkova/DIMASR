"""Training / eval loop for encoder regression."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from .metrics import summary_from_df
from .model import EncoderRegressor, encode_batch, invert_scale, load_tokenizer, scale_targets


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, use_prefix: bool):
        self.df = df.reset_index(drop=True)
        self.use_prefix = use_prefix

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        prefix = f"{r.lang}|{r.domain}" if self.use_prefix else None
        item = {
            "aspect": r.Aspect,
            "text": r.Text,
            "prefix": prefix,
            "v": float(r.V) if "V" in r and pd.notna(r.V) else None,
            "a": float(r.A) if "A" in r and pd.notna(r.A) else None,
            "row": i,
        }
        return item


def make_collate(tokenizer, max_length):
    def collate(batch):
        prefixes = [b["prefix"] for b in batch]
        use_p = prefixes[0] is not None
        enc = encode_batch(
            tokenizer,
            [b["aspect"] for b in batch],
            [b["text"] for b in batch],
            prefixes if use_p else None,
            max_length,
        )
        vs = [b["v"] for b in batch]
        labelled = vs[0] is not None
        out = dict(enc)
        out["rows"] = [b["row"] for b in batch]
        if labelled:
            y = torch.tensor([[b["v"], b["a"]] for b in batch], dtype=torch.float32)
            out["labels"] = y
        return out

    return collate


def dataset_weights(df: pd.DataFrame, temperature: float = 0.5) -> torch.Tensor:
    counts = df["dataset"].value_counts().to_dict()
    w = df["dataset"].map(lambda d: counts[d] ** (-temperature)).astype(float).values
    return torch.as_tensor(w, dtype=torch.double)


def train_model(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    out_dir: Path,
    model_name: str = "xlm-roberta-base",
    use_prefix: bool = False,
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 2e-5,
    max_length: int = 128,
    seed: int = 42,
    patience: int = 2,
    use_sampler: bool = True,
    device: str | None = None,
) -> dict:
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(model_name)
    model = EncoderRegressor(model_name).to(device)
    train_ds = PairDataset(train_df, use_prefix)
    dev_ds = PairDataset(dev_df, use_prefix)
    collate = make_collate(tok, max_length)
    if use_sampler:
        sampler = WeightedRandomSampler(dataset_weights(train_df), num_samples=len(train_df), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.MSELoss()
    best = {"primary": -1e9}
    bad = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"epoch {epoch}"):
            labels = scale_targets(batch.pop("labels").to(device))
            batch.pop("rows")
            batch = {k: v.to(device) for k, v in batch.items()}
            pred = model(**batch)
            loss = loss_fn(pred, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        pred_dev = predict_df(model, tok, dev_df, use_prefix, batch_size, max_length, device)
        stats = summary_from_df(pred_dev)
        row = {
            "epoch": epoch,
            "train_mse": float(np.mean(losses)),
            "dev_primary": stats["primary"],
            "dev_mean_rmse": stats["mean_rmse"],
            "per_dataset_rmse": stats["per_dataset_rmse"],
        }
        history.append(row)
        print(row["epoch"], row["dev_primary"], row["dev_mean_rmse"])
        if stats["primary"] > best["primary"]:
            best = {"primary": stats["primary"], "mean_rmse": stats["mean_rmse"], "epoch": epoch, "rmse": stats["per_dataset_rmse"]}
            torch.save({"model": model.state_dict(), "model_name": model_name, "use_prefix": use_prefix, "max_length": max_length}, out_dir / "best.pt")
            pred_dev.to_csv(out_dir / "dev_preds.csv", index=False)
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    (out_dir / "history.json").write_text(json.dumps({"history": history, "best": best}, indent=2, default=float))
    return best


@torch.no_grad()
def predict_df(model, tokenizer, df, use_prefix, batch_size, max_length, device):
    model.eval()
    ds = PairDataset(df, use_prefix)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate(tokenizer, max_length))
    preds = []
    for batch in loader:
        batch.pop("labels", None)
        rows = batch.pop("rows")
        batch = {k: v.to(device) for k, v in batch.items()}
        y = invert_scale(model(**batch)).cpu().numpy()
        preds.append(y)
    y = np.vstack(preds)
    out = df.copy()
    out["pred_V"] = np.clip(y[:, 0], 1, 9)
    out["pred_A"] = np.clip(y[:, 1], 1, 9)
    return out


def load_trained(ckpt: Path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    model = EncoderRegressor(blob["model_name"])
    model.load_state_dict(blob["model"])
    model.to(device)
    tok = load_tokenizer(blob["model_name"])
    return model, tok, blob, device
