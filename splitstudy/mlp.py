"""A small neural network trained with early stopping on a dev set."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from splitstudy import task

MLP_PARAMS = dict(
    hidden=[64, 32],
    dropout=0.2,
    lr=1e-3,
    weight_decay=1e-5,
    batch_size=1024,
    max_epochs=30,
    patience=3,
    seed=0,
    n_seeds=1,  # >1: average the predictions of that many seeds.
    one_per_month=False,  # Daily rows: each epoch uses one random day per stock-month.
    batchnorm=False,  # Batch normalization after each hidden layer's weights.
    verbose=False,
)


class MLP(nn.Module):
    def __init__(self, n_in, hidden, dropout, n_out=1, batchnorm=False):
        super().__init__()
        self.n_out = n_out
        layers, width = [], n_in
        for size in hidden:
            norm = [nn.BatchNorm1d(size)] if batchnorm else []
            layers += [nn.Linear(width, size), *norm, nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, n_out))  # Logits: the loss applies the sigmoid or softmax.
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        out = self.net(x)
        return out.squeeze(-1) if self.n_out == 1 else out


def _tensor(df, features):
    return torch.tensor(df[features].fillna(0.5).to_numpy(), dtype=torch.float32)


def fit_predict_mlp(train, dev, test, features, y, params=MLP_PARAMS):
    n = params.get("n_seeds", 1)
    if n > 1:  # Seed averaging: one run moves by about 0.02 IC from the seed alone.
        one = {**params, "n_seeds": 1}
        return np.mean(
            [
                fit_predict_mlp(train, dev, test, features, y, {**one, "seed": params["seed"] + k})
                for k in range(n)
            ],
            axis=0,
        )
    torch.manual_seed(params["seed"])
    x, t = (
        _tensor(train, features),
        task.target(train, y),
    )
    t, mu, sd = task.scale(t)
    t = torch.from_numpy(t)
    if params.get("one_per_month"):
        groups = pd.factorize(train.ticker.astype(str) + train.date.dt.strftime("%Y%m"))[0]
    x_dev, y_dev = _tensor(dev, features), task.target(dev, y)
    model = MLP(len(features), params["hidden"], params["dropout"], task.n_out(), params.get("batchnorm", False))
    opt = torch.optim.Adam(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    loss_fn = task.loss_fn()
    best_auc, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(params["max_epochs"]):
        model.train()  # Dropout on.
        order = torch.randperm(len(x))
        if params.get("one_per_month"):  # Keep the first row of each stock-month in this order.
            first = np.unique(groups[order.numpy()], return_index=True)[1]
            order = order[np.sort(first)]
        for idx in order.split(params["batch_size"]):
            loss = loss_fn(model(x[idx]), t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()  # Dropout off.
        with torch.no_grad():
            out = model(x_dev)
            pred = task.output(out) if task.MULTICLASS else out.numpy()
            if params.get("dev_metric") == "per_date":  # The study's metric: mean daily rank correlation.
                dev_auc = pd.DataFrame({"d": dev.date.to_numpy(), "p": pred, "y": np.asarray(y_dev)}).groupby(
                    "d").apply(lambda g: g.p.corr(g.y, method="spearman")).mean()
            else:
                dev_auc = task.dev_score(y_dev, pred)
        if params["verbose"]:
            print(f"epoch {epoch}: train loss {loss.item():.4f}, dev AUC {dev_auc:.4f}")
        if dev_auc > best_auc:
            best_auc, bad_epochs = dev_auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= params["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return task.output(model(_tensor(test, features)), mu, sd)
