"""A small Transformer over each stock's monthly history, trained like the MLP.

arch="lstm" or "cnn" swaps the encoder for an LSTM or a dilated CNN, with the same input and training."""

import numpy as np
import torch
from torch import nn

from splitstudy import task

from splitstudy.sequences import HISTORY

TF_PARAMS = dict(
    d_model=32,
    heads=4,
    layers=2,
    ff=64,
    dropout=0.1,
    lr=1e-3,
    weight_decay=1e-5,
    batch_size=1024,
    max_epochs=20,
    patience=3,
    seed=0,
    verbose=False,
    arch="transformer",  # Or "lstm" / "cnn" (same input and training).
)


class StockTransformer(nn.Module):
    def __init__(self, n_in, d_model, heads, layers, ff, dropout, n_out=1):
        super().__init__()
        self.n_out = n_out
        self.inp = nn.Linear(n_in, d_model)
        self.pos = nn.Parameter(torch.zeros(HISTORY + 1, d_model))  # Learned positions.
        layer = nn.TransformerEncoderLayer(
            d_model, heads, ff, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_out)

    def forward(
        self, x, pad
    ):  # x: (batch, 24, inputs), pad: True where a month is missing.
        h = self.encoder(self.inp(x) + self.pos, src_key_padding_mask=pad)
        out = self.head(h[:, -1])  # The last step is the row's own date.
        return out.squeeze(-1) if self.n_out == 1 else out


class StockLSTM(nn.Module):
    """One LSTM layer over the months. Missing months get the neutral rank 0.5 and a flag."""

    def __init__(self, n_in, d_model, dropout, n_out=1):
        super().__init__()
        self.n_out = n_out
        self.inp = nn.Linear(n_in + 1, d_model)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_out)

    def forward(self, x, pad):
        x = torch.cat([x.masked_fill(pad[..., None], 0.5), (~pad)[..., None].float()], dim=-1)
        h, _ = self.lstm(torch.relu(self.inp(x)))
        out = self.head(self.drop(h[:, -1]))  # The last step is the row's own date.
        return out.squeeze(-1) if self.n_out == 1 else out


class StockCNN(nn.Module):
    """Causal dilated 1-D convolutions over the months (kernel 3, dilations 1, 2, 4, 8).

    The last step covers the whole 24-month history. Missing months are handled as in StockLSTM.
    """

    def __init__(self, n_in, d_model, dropout, n_out=1):
        super().__init__()
        self.n_out = n_out
        self.inp = nn.Conv1d(n_in + 1, d_model, 1)
        self.dilations = (1, 2, 4, 8)
        self.convs = nn.ModuleList(nn.Conv1d(d_model, d_model, 3, dilation=d) for d in self.dilations)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_out)

    def forward(self, x, pad):
        x = torch.cat([x.masked_fill(pad[..., None], 0.5), (~pad)[..., None].float()], dim=-1)
        h = torch.relu(self.inp(x.transpose(1, 2)))  # (batch, channels, months)
        for d, conv in zip(self.dilations, self.convs):  # Left padding keeps it causal.
            h = h + self.drop(torch.relu(conv(nn.functional.pad(h, (2 * d, 0)))))  # Residual.
        out = self.head(h[:, :, -1])
        return out.squeeze(-1) if self.n_out == 1 else out


def _batch(store, hist, last, idx):
    """23 past month-ends from the store, then the row itself, plus the padding mask."""
    h = hist[idx]
    x = np.concatenate([store.x[h], last[idx][:, None, :]], axis=1)
    pad = np.concatenate([h == store.pad, np.zeros((len(idx), 1), bool)], axis=1)
    return torch.from_numpy(x), torch.from_numpy(pad)


def _scores(model, store, hist, last, batch_size=8192):
    with torch.no_grad():
        return torch.cat(
            [
                model(
                    *_batch(
                        store, hist, last, np.arange(s, min(s + batch_size, len(last)))
                    )
                )
                for s in range(0, len(last), batch_size)
            ]
        )


def fit_predict_transformer(
    store, train, h_train, dev, h_dev, test, h_test, features, y, params=TF_PARAMS
):
    n = params.get("n_seeds", 1)
    if n > 1:  # Seed averaging: one run's 63-day IC moves by up to 0.10 with the seed.
        one = {**params, "n_seeds": 1}
        return np.mean(
            [
                fit_predict_transformer(
                    store, train, h_train, dev, h_dev, test, h_test, features, y,
                    {**one, "seed": params["seed"] + k},
                )
                for k in range(n)
            ],
            axis=0,
        )
    torch.manual_seed(params["seed"])
    rng = np.random.default_rng(params["seed"])
    last_tr, last_dev, last_te = (
        df[features].fillna(0.5).to_numpy(np.float32) for df in (train, dev, test)
    )
    t, mu, sd = task.scale(task.target(train, y))
    t = torch.from_numpy(t)
    y_dev = task.target(dev, y)
    arch = params.get("arch", "transformer")
    if arch == "lstm":
        model = StockLSTM(len(features), params["d_model"], params["dropout"], task.n_out())
    elif arch == "cnn":
        model = StockCNN(len(features), params["d_model"], params["dropout"], task.n_out())
    else:
        model = StockTransformer(
            len(features),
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
    n_batches = max(1, len(t) // params["batch_size"])
    best_auc, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(params["max_epochs"]):
        model.train()
        for idx in np.array_split(rng.permutation(len(t)), n_batches):
            loss = loss_fn(
                model(*_batch(store, h_train, last_tr, idx)), t[torch.from_numpy(idx)]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        out = _scores(model, store, h_dev, last_dev)
        dev_auc = task.dev_score(
            y_dev, task.output(out) if task.MULTICLASS else out.numpy()
        )
        if params["verbose"]:
            print(
                f"epoch {epoch}: train loss {loss.item():.4f}, dev AUC {dev_auc:.4f}",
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
    return task.output(_scores(model, store, h_test, last_te), mu, sd)
