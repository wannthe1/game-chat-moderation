"""Extra TRAINING data for two known failures: identity bias and disguised spelling.

In CONDA, 93% of training messages containing "gay" are toxic, so a model learns the
word itself is an insult. Harmless uses from Civil Comments and short templates fix that.
"""
import functools
import hashlib
import random

import pandas as pd

from .build_data import ROOT
from .text import clean

IDENTITY = (r"\b(?:gay|lesbian|trans|transgender|bisexual|muslims?|islam|jewish|jews?|christians?|hindu|black|white|"
            r"asian|chinese|russians?|mexican|indian|african|latino|deaf|blind|disabled|autistic|girls?|wom[ae]n|"
            r"female|mom|mother)\b")

# Civil Comments is long-form news text, so short chat-style examples are needed too.
WHO = ["gay", "lesbian", "bisexual", "trans", "muslim", "christian", "jewish", "black", "asian", "chinese",
       "russian", "mexican", "african", "deaf", "blind", "disabled", "autistic"]
SAFE = ["im {}", "i am {} btw", "hi im {} and new here", "my friend is {}", "any {} players on tonight", "my teacher is {}",
        "our healer is {} and super friendly", "he said he is {}", "is anyone else here {}", "my cousin is {} too"]
TOXIC = ["i hate {} people", "{} people are trash", "shut up you {} loser", "no {} players allowed", "{} idiot uninstall",
         "of course the {} one is feeding"]
FAMILY_SAFE = ["my mom is calling brb", "my mom plays this too", "say hi to your mom", "my mother made pizza", "mom says one more game",
               "my dad is watching me play", "my sister wants a turn"]
FAMILY_TOXIC = ["your mom is trash", "cry to your mom loser", "ur mom raised an idiot"]


def _bucket(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 100


@functools.lru_cache(maxsize=1)
def load_civil() -> pd.DataFrame:
    """Short comments mentioning an identity. HF `validation` -> train, HF `test` -> val/test."""
    parts = []
    for name in ("validation", "test"):
        d = pd.read_parquet(ROOT / f"data/raw/civil/{name}.parquet", columns=["text", "toxicity"])
        d = d[d["text"].str.len().between(5, 150) & d["text"].str.contains(IDENTITY, case=False)]
        d = d[(d["toxicity"] <= 0.1) | (d["toxicity"] >= 0.5)]  # drop cases raters disagreed on
        text = d["text"].map(clean)
        split = "train" if name == "validation" else text.map(lambda t: "val" if _bucket(t) < 30 else "test")
        parts.append(pd.DataFrame({"text": text, "toxic": (d["toxicity"] >= 0.5).astype(int), "scam": 0,
                                   "split": split, "source": "civil"}))
    df = pd.concat(parts, ignore_index=True)
    return df[df["text"] != ""].drop_duplicates("text", ignore_index=True)


def handwritten_tests() -> set[str]:
    """Hand-written test messages, which must never be trained on."""
    files = ("challenge.csv", "challenge_v2.csv", "challenge_v3_disguise.csv")
    return {clean(t) for f in files for t in pd.read_csv(ROOT / "data/handwritten" / f)["text"]}


def identity_templates() -> list[dict]:
    rows = [(t.format(w), 0) for w in WHO for t in SAFE] + [(t.format(w), 1) for w in WHO for t in TOXIC]
    rows += [(t, 0) for t in FAMILY_SAFE] + [(t, 1) for t in FAMILY_TOXIC]
    banned = handwritten_tests()
    return [dict(text=clean(t), toxic=y, scam=0, source="identity_template") for t, y in rows if clean(t) not in banned]


LEET = {"a": "4@", "e": "3", "i": "1!", "o": "0", "s": "5$", "t": "7", "b": "8", "g": "9"}


def disguise(text: str, rng: random.Random) -> str:
    """Hide a message the way players dodge filters."""
    words = text.split()
    if len(text) <= 14 and rng.random() < 0.3:  # t r a s h   t e a m
        return " ".join(text.replace(" ", ""))
    picks = [i for i, w in enumerate(words) if len(w) >= 3 and w.isalpha() and w != "urltoken"]
    for i in rng.sample(picks, min(len(picks), rng.randint(1, 3))):
        w, how = words[i], rng.random()
        if how < 0.55:
            w = "".join(rng.choice(LEET[c]) if c in LEET and rng.random() < 0.7 else c for c in w)
        elif how < 0.75:
            w = rng.choice([" ", ".", "-", "_"]).join(w)
        elif how < 0.9:
            k = rng.randrange(1, len(w))
            w = w[:k] + "*" + w[k + 1:]
        else:
            k = rng.randrange(1, len(w))
            w = w[:k] + w[k] * 2 + w[k:]
        words[i] = w
    return " ".join(words)


def robust_train(train: pd.DataFrame, seed: int = 11, disguised: bool = True) -> pd.DataFrame:
    """Original rows + identity rows + disguised copies.

    Copies are drawn at the same rate from safe and harmful rows. If only harmful ones
    were disguised, the model would learn that odd spelling itself is harmful.
    """
    civil = load_civil()
    base = pd.concat([train, civil[civil["split"] == "train"], pd.DataFrame(identity_templates() * 3)], ignore_index=True)
    if not disguised:
        return base[["text", "toxic", "scam", "source"]]
    rng = random.Random(seed)
    copies = base.sample(frac=0.35, random_state=seed).copy()
    before = copies["text"]
    copies["text"] = [disguise(t, rng) for t in before]
    copies = copies[copies["text"] != before].assign(source="disguised")
    return pd.concat([base, copies], ignore_index=True)[["text", "toxic", "scam", "source"]]


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data/processed/messages.csv", keep_default_na=False)
    out = robust_train(df[df["split"] == "train"])
    print(out.groupby("source")[["toxic", "scam"]].agg(["size", "mean"]).round(3))
    c = load_civil()
    print(c.groupby("split")["toxic"].agg(["size", "sum"]))
    print(out[out["source"] == "disguised"].sample(12, random_state=1)[["text", "toxic", "scam"]].to_string())
