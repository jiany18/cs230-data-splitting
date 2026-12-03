"""Transformer over each stock's last 800 trading days of returns (and optional daily channels), joined with the ranked inputs.

Daily values load from data/processed/daily_returns.npz or daily_paths.npz (scripts/build_daily_paths.py).
Days are cut into 40 blocks of 20 and days before a stock's first price are masked.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from splitstudy import task

DAYS, BLOCK = 800, 20
PP_PARAMS = dict(
    d_model=64,
    heads=4,
    layers=2,
    dropout=0.1,
    lr=1e-3,
    weight_decay=1e-5,
    batch_size=512,
    max_epochs=20,
    patience=3,
    seed=0,
    n_seeds=1,
    verbose=False,
)
SCALE = (
    0.03  # About one daily standard deviation of returns, so they are near unit scale.
)


class PricePaths:
    """Looks up any (ticker, date) row's last DAYS days of values."""

    def __init__(self, path="data/processed/daily_returns.npz"):
        z = np.load(path, allow_pickle=True)
        r = (
            z["paths"] if "paths" in z else z["returns"][None]
        )  # channels x dates x tickers
        pad = np.full((r.shape[0], DAYS, r.shape[2]), np.nan, np.float32)
        pad[1:] = 0.0  # Channel 0 (the return) alone marks a day as unknown.
        self.r = (
            np.concatenate([pad, r], axis=1).transpose(1, 2, 0).copy()
        )  # dates x tickers x channels
        self.channels = r.shape[0]
        self.dates = pd.DatetimeIndex(z["dates"])
        self.tickers = pd.Index(z["tickers"])

    def locate(self, df):
        ri = (
            self.dates.get_indexer(df.date) + DAYS
        )  # Row of the day itself in the padded matrix.
        ci = self.tickers.get_indexer(df.ticker)
        return np.where((ri >= DAYS) & (ci >= 0), ri, -1), ci

    def windows(self, ri, ci):
        """(len, DAYS, channels) values ending on each row's own day, oldest first."""
        out = np.full((len(ri), DAYS, self.channels), np.nan, np.float32)
        ok = ri >= 0
        idx = ri[ok, None] + np.arange(-DAYS + 1, 1)[None, :]
        out[ok] = self.r[idx, ci[ok, None]]
        return out


class PricePathNet(nn.Module):
    def __init__(self, n_feats, d_model, heads, layers, dropout, channels=1):
        super().__init__()
        self.embed = nn.Linear(
            (channels + 1) * BLOCK, d_model
        )  # Each block's values and known-mask.
        self.pos = nn.Parameter(torch.zeros(DAYS // BLOCK, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, heads, 2 * d_model, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.feats = nn.Sequential(
            nn.Linear(n_feats, 64), nn.ReLU(), nn.Dropout(dropout)
        )
        self.head = nn.Sequential(
            nn.Linear(d_model + 64, 32), nn.ReLU(), nn.Linear(32, task.n_out())
        )

    def forward(self, path, feats):
        known = torch.isfinite(path[..., 0])  # (batch, DAYS): days with a price.
        x = torch.nan_to_num(path, nan=0.0)
        x = torch.cat([x[..., :1] / SCALE, x[..., 1:]], -1).clamp(
            -10, 10
        ) * known.unsqueeze(-1)
        n = len(x)
        blocks = torch.cat(
            [x.reshape(n, -1, BLOCK * x.shape[-1]), known.float().view(n, -1, BLOCK)],
            -1,
        )
        empty = ~known.view(n, -1, BLOCK).any(-1)  # Blocks with no known day.
        empty[:, -1] = (
            False  # Keep at least one block so attention has something to read.
        )
        h = self.encoder(self.embed(blocks) + self.pos, src_key_padding_mask=empty)
        h = (h * (~empty).unsqueeze(-1)).sum(1) / (~empty).sum(1, keepdim=True)
        out = self.head(torch.cat([h, self.feats(feats)], -1))
        return out.squeeze(-1) if out.shape[-1] == 1 else out


def _feats(df, features):
    return torch.tensor(df[features].fillna(0.5).to_numpy(), dtype=torch.float32)


def _predict(model, paths, ri, ci, x, batch=4096):
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(ri), batch):
            p = torch.from_numpy(paths.windows(ri[s : s + batch], ci[s : s + batch]))
            outs.append(model(p, x[s : s + batch]))
    return torch.cat(outs)


def fit_predict_pricepath(paths, train, dev, test, features, y, params=PP_PARAMS):
    n = params.get("n_seeds", 1)
    if n > 1:
        one = {**params, "n_seeds": 1}
        return np.mean(
            [
                fit_predict_pricepath(
                    paths,
                    train,
                    dev,
                    test,
                    features,
                    y,
                    {**one, "seed": params["seed"] + k},
                )
                for k in range(n)
            ],
            axis=0,
        )
    torch.manual_seed(params["seed"])
    rng = np.random.default_rng(params["seed"])
    ri, ci = paths.locate(train)
    x, t = _feats(train, features), task.target(train, y)
    t, mu, sd = task.scale(t)
    t = torch.from_numpy(t)
    dri, dci = paths.locate(dev)
    x_dev, y_dev = _feats(dev, features), task.target(dev, y)
    model = PricePathNet(
        len(features),
        params["d_model"],
        params["heads"],
        params["layers"],
        params["dropout"],
        paths.channels,
    )
    opt = torch.optim.Adam(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    loss_fn = task.loss_fn()
    best, best_state, bad = -1.0, None, 0
    for epoch in range(params["max_epochs"]):
        model.train()
        for idx in np.array_split(
            rng.permutation(len(ri)), max(1, len(ri) // params["batch_size"])
        ):
            p = torch.from_numpy(paths.windows(ri[idx], ci[idx]))
            loss = loss_fn(model(p, x[idx]), t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        out = _predict(model, paths, dri, dci, x_dev)
        score = task.dev_score(
            y_dev, task.output(out) if task.MULTICLASS else out.numpy()
        )
        if params["verbose"]:
            print(
                f"epoch {epoch}: train loss {loss.item():.4f}, dev score {score:.4f}",
                flush=True,
            )
        if score > best:
            best, bad = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= params["patience"]:
                break
    model.load_state_dict(best_state)
    tri, tci = paths.locate(test)
    return task.output(_predict(model, paths, tri, tci, _feats(test, features)), mu, sd)
