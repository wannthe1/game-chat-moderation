"""Combine CONDA and synthetic messages into data/processed/messages.csv."""
import hashlib

import pandas as pd

from . import ROOT
from .scam_data import generate
from .text import clean

OUT = ROOT / "data/processed/messages.csv"


def match_split(match_id) -> str:
    """Stable 70/15/15 split. CONDA's own files share matches, so we re-split."""
    bucket = int(hashlib.sha256(str(match_id).encode()).hexdigest(), 16) % 100
    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


def load_conda() -> pd.DataFrame:
    raw = pd.concat([pd.read_csv(ROOT / f"data/raw/conda/CONDA_{s}.csv", keep_default_na=False)
                     for s in ("train", "valid")])
    # Player names and IDs are deliberately not carried over.
    return pd.DataFrame({
        "text": raw["utterance"],
        "toxic": raw["intentClass"].isin(["E", "I"]).astype(int),  # explicit or implicit
        "scam": 0,
        "split": raw["matchId"].map(match_split),
        "source": "conda",
        "group": "match-" + raw["matchId"].astype(str),
    })


def build() -> pd.DataFrame:
    df = pd.concat([load_conda(), pd.DataFrame(generate())], ignore_index=True)
    df["text"] = df["text"].map(clean)
    df = df[df["text"] != ""]
    # Repeats of one text inside a split add no information.
    df = df.drop_duplicates(["text", "toxic", "scam", "split"])
    # Short chat like "gg" recurs in every match; flag it so we can also score unseen text only.
    train_text = set(df.loc[df["split"] == "train", "text"])
    df["seen_in_train"] = df["text"].isin(train_text)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.groupby(["split", "source"])[["toxic", "scam"]].agg(["size", "sum"]))
