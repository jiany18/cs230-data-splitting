"""Scores news articles with FinBERT: sentiment probabilities and a text embedding.

Workers claim one month at a time with a lock file, and a rerun skips scored months.
Run: .venv/bin/python scripts/score_news.py --source massive_news --worker 0 --workers 4
"""

import argparse
import html
import os
import pathlib
import re
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "ProsusAI/finbert"
MAX_TOKENS = 96
BATCH = 64
TAG = re.compile(r"<[^>]+>")


def clean(s):
    return TAG.sub(" ", html.unescape(s)).strip() if isinstance(s, str) else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="massive_news")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reverse", action="store_true", help="newest month first")
    ap.add_argument("--batch", type=int, default=BATCH, help="512 or more on a GPU")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    src = pathlib.Path("data/raw") / args.source
    out = pathlib.Path("data/processed/news_scores") / args.source
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval().to(device)
    print(f"device: {device}", flush=True)
    labels = {
        v: k for k, v in model.config.id2label.items()
    }  # positive / negative / neutral
    files = sorted(src.glob("*.parquet"), reverse=args.reverse)[
        args.worker :: args.workers
    ]
    for f in files:
        dst = out / f.name
        lock = out / f"{f.stem}.lock"
        if dst.exists():
            continue
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))  # Claim the month.
        except FileExistsError:
            continue
        df = pd.read_parquet(f)
        if df.empty:
            df.assign(p_pos=[], p_neg=[], p_neu=[]).to_parquet(dst, index=False)
            lock.unlink(missing_ok=True)
            continue
        key = "id" if "id" in df else "benzinga_id"
        summary = df["description"] if "description" in df else df.get("teaser")
        text = (df.title.map(clean) + ". " + summary.map(clean)).str.slice(0, 1000)
        order = np.argsort(text.str.len().to_numpy())
        probs = np.zeros((len(df), 3), np.float32)
        emb = np.zeros((len(df), model.config.hidden_size), np.float16)
        t0 = time.time()
        with torch.no_grad():
            for s in range(0, len(order), args.batch):
                idx = order[s : s + args.batch]
                enc = tok(
                    text.iloc[idx].tolist(),
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                ).to(device)
                o = model(**enc, output_hidden_states=True)
                probs[idx] = torch.softmax(o.logits, 1).cpu().numpy()
                emb[idx] = o.hidden_states[-1][:, 0].cpu().numpy().astype(np.float16)
        res = pd.DataFrame(
            {
                key: df[key].to_numpy(),
                "p_pos": probs[:, labels["positive"]],
                "p_neg": probs[:, labels["negative"]],
                "p_neu": probs[:, labels["neutral"]],
            }
        )
        np.save(out / f"{f.stem}_emb.npy", emb)
        res.to_parquet(dst, index=False)  # Written last: marks the month as done.
        lock.unlink(missing_ok=True)
        print(
            f"{f.stem}: {len(df):,} articles, {len(df) / (time.time() - t0):.0f}/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
