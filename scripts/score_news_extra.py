"""Scores news articles with FinBERT-FLS (forward-looking statements) and FinBERT-ESG.

Uses the same text and lock-file workers as scripts/score_news.py, with int8-quantized linear layers for CPU speed.
Run: .venv/bin/python scripts/score_news_extra.py --worker 0 --workers 4
"""

import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from score_news import clean

MODELS = {
    "fls": ("yiyanghkust/finbert-fls", ["fls_not", "fls_nonspec", "fls_spec"]),
    "esg": ("yiyanghkust/finbert-esg", ["esg_none", "esg_env", "esg_soc", "esg_gov"]),
}
BATCH = 64
MAX_TOKENS = 64  # Headline and the summary's start. 96 would take 1.5x as long.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    src = pathlib.Path("data/raw/massive_news")
    out = pathlib.Path("data/processed/news_scores_flsesg/massive_news")
    out.mkdir(parents=True, exist_ok=True)
    nets = {}
    for k, (name, cols) in MODELS.items():
        model = AutoModelForSequenceClassification.from_pretrained(name).eval()
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        # Column order follows the model's own label ids.
        nets[k] = (AutoTokenizer.from_pretrained(name), model, cols)
    for f in sorted(src.glob("*.parquet"))[args.worker :: args.workers]:
        dst = out / f.name
        lock = out / f"{f.stem}.lock"
        if dst.exists():
            continue
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))  # Claim the month.
        except FileExistsError:
            continue
        df = pd.read_parquet(f)
        res = {"id": df["id"].to_numpy() if "id" in df else np.array([], object)}
        t0 = time.time()
        if len(df):
            text = (df.title.map(clean) + ". " + df.description.map(clean)).str.slice(
                0, 1000
            )
            order = np.argsort(text.str.len().to_numpy())
            for tok, model, cols in nets.values():
                probs = np.zeros((len(df), len(cols)), np.float32)
                with torch.no_grad():
                    for s in range(0, len(order), BATCH):
                        idx = order[s : s + BATCH]
                        enc = tok(
                            text.iloc[idx].tolist(),
                            padding=True,
                            truncation=True,
                            max_length=MAX_TOKENS,
                            return_tensors="pt",
                        )
                        probs[idx] = torch.softmax(model(**enc).logits, 1).numpy()
                res.update({c: probs[:, i] for i, c in enumerate(cols)})
        else:
            res.update(
                {
                    c: np.array([], np.float32)
                    for *_, cols in nets.values()
                    for c in cols
                }
            )
        pd.DataFrame(res).to_parquet(dst, index=False)
        lock.unlink(missing_ok=True)
        print(
            f"{f.stem}: {len(df):,} articles, {len(df) / max(time.time() - t0, 1e-9):.0f}/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
