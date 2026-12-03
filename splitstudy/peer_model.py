"""MASTER-style model: a Transformer encodes each stock's monthly history, then attends over its peers.

Peers (peers.py) are context only: their inputs are used, their labels never are.
Batches are whole dates, so each stock is encoded once per date.
"""

import numpy as np
import pandas as pd
from splitstudy import peers, task
from splitstudy.sequences import HISTORY
from splitstudy.transformer import TF_PARAMS
import torch
from torch import nn

PEER_PARAMS = dict(TF_PARAMS)


class PeerContext:
    """Every stock on the given dates (not just labeled rows), with histories and peers."""

    def __init__(self, panel, dates, store, peer_table, features):
        ctx = panel[panel.date.isin(dates)].sort_values(["date", "ticker"])
        ctx = ctx[["date", "ticker"] + features].reset_index(drop=True)
        self.store = store
        self.last = ctx[features].fillna(0.5).to_numpy(np.float32)
        self.hist = store.history(ctx)
        self.peers = torch.from_numpy(
            peers.positions(ctx, peer_table).astype(np.int64)
        )
        d = ctx.date.to_numpy()
        self.starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
        self.ends = np.r_[self.starts[1:], len(ctx)]
        self.block = np.repeat(
            np.arange(len(self.starts)), self.ends - self.starts
        )
        self._keys = ctx[["date", "ticker"]].assign(g=np.arange(len(ctx)))

    def locate(self, df: pd.DataFrame) -> np.ndarray:
        """Each row's position in the context, matched on date and ticker."""
        g = df[["date", "ticker"]].merge(self._keys, how="left").g
        if g.isna().any():
            raise ValueError(f"{int(g.isna().sum())} rows have no context row")
        return g.to_numpy(np.int64)

    def date_batch(self, b):
        """The b-th date's stocks: (n, 24, inputs) sequences and their padding mask."""
        s, e = self.starts[b], self.ends[b]
        h = self.hist[s:e]
        x = np.concatenate([self.store.x[h], self.last[s:e, None, :]], axis=1)
        pad = np.concatenate(
            [h == self.store.pad, np.zeros((e - s, 1), bool)], axis=1
        )
        return torch.from_numpy(x), torch.from_numpy(pad)

    def by_date(self, g):
        """Splits target positions g by date: (date index, indices into g) pairs."""
        blocks = self.block[g]
        order = np.argsort(blocks, kind="stable")
        cuts = np.flatnonzero(np.diff(blocks[order])) + 1
        return [(blocks[idx[0]], idx) for idx in np.split(order, cuts)]


class PeerTransformer(nn.Module):

    def __init__(self, n_in, d_model, heads, layers, ff, dropout, n_out=1):
        super().__init__()
        self.n_out = n_out
        self.inp = nn.Linear(n_in, d_model)
        self.pos = nn.Parameter(torch.zeros(HISTORY + 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, heads, ff, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, enable_nested_tensor=False
        )
        self.cross = nn.MultiheadAttention(
            d_model, heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(2 * d_model, n_out)

    def forward(self, x, pad, target, peer_pos):
        """Scores target rows given one date's stocks (x, pad) and their peers (peer_pos, -1 if none)."""
        e = self.encoder(self.inp(x) + self.pos, src_key_padding_mask=pad)[
            :, -1
        ]
        q = e[target]
        idx = torch.cat(
            [target[:, None], peer_pos.clamp(min=0)], 1
        )  # Self first.
        mask = torch.cat(
            [torch.zeros_like(idx[:, :1], dtype=torch.bool), peer_pos < 0], 1
        )
        z, _ = self.cross(q[:, None], e[idx], e[idx], key_padding_mask=mask)
        z = self.norm(q + z[:, 0])
        out = self.head(torch.cat([q, z], 1))
        return out.squeeze(-1) if self.n_out == 1 else out


def _logits(model, ctx, g, b, idx):
    s = ctx.starts[b]
    x, pad = ctx.date_batch(b)
    target = torch.from_numpy(g[idx] - s)
    return model(x, pad, target, ctx.peers[torch.from_numpy(g[idx])])


def _scores(model, ctx, g):
    out = torch.empty((len(g), model.n_out) if model.n_out > 1 else len(g))
    with torch.no_grad():
        for b, idx in ctx.by_date(g):
            out[torch.from_numpy(idx)] = _logits(model, ctx, g, b, idx)
    return out


def fit_predict_peers(
    ctx, g_train, y_train, g_dev, y_dev, test_ctx, g_test, params=PEER_PARAMS
):
    """Fits on ctx rows g_train, stopping on g_dev. Returns probabilities for test_ctx rows g_test."""
    torch.manual_seed(params["seed"])
    rng = np.random.default_rng(params["seed"])
    t, mu, sd = task.scale(np.asarray(y_train))
    t = torch.from_numpy(t)
    model = PeerTransformer(
        ctx.last.shape[1],
        params["d_model"],
        params["heads"],
        params["layers"],
        params["ff"],
        params["dropout"],
        task.n_out(),
    )
    opt = torch.optim.Adam(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    loss_fn = task.loss_fn()
    batches = ctx.by_date(g_train)  # One step per date.
    best_auc, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(params["max_epochs"]):
        model.train()
        for k in rng.permutation(len(batches)):
            b, idx = batches[k]
            loss = loss_fn(
                _logits(model, ctx, g_train, b, idx), t[torch.from_numpy(idx)]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        out = _scores(model, ctx, g_dev)
        dev_auc = task.dev_score(
            y_dev, task.output(out) if task.MULTICLASS else out.numpy()
        )
        if params["verbose"]:
            print(
                f"epoch {epoch}: train loss {loss.item():.4f}, dev AUC"
                f" {dev_auc:.4f}",
                flush=True,
            )
        if dev_auc > best_auc:
            best_auc, bad_epochs = dev_auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= params["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return task.output(_scores(model, test_ctx, g_test), mu, sd)
