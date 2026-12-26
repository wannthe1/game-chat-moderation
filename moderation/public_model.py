"""Train the small CONDA-free model used by the public browser demo in docs/.

Run: python -m moderation.public_model --base electra-small minilm distilbert
CONDA and the hand-written tests only measure the result. They never pick a model, epoch or cutoff.
"""
import argparse
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from . import ROOT, calibration
from .decode import decode, use_vocabulary
from .evaluate import LABELS, evaluate_v3, load, masks, score
from .finetune import train_model
from .public_data import build
from .text import clean

OUT = ROOT / "models/public"
POLICY = json.loads((ROOT / "moderation/policy.json").read_text())  # same cutoffs as the main model
BASES = {  # all three licenses allow sharing the result
    "electra-small": ("google/electra-small-discriminator", "fa8239aadc095e9164941d05878b98afe9b953c3", 1e-4),  # Apache 2.0
    "minilm": ("nreimers/MiniLM-L6-H384-uncased", "3276f0fac9d818781d7a1327b3ff818fc4e643c0", 6e-5),  # MIT
    "distilbert": ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be", 3e-5),  # Apache 2.0
}


def build_vocabulary(train) -> None:
    """Known words for the spelling decoder. Game words count more, as chat words do in decode.py."""
    chat, news = Counter(), Counter()
    for text, source in zip(train["text"], train["source"]):
        (news if source == "civil" else chat).update(re.findall(r"[a-z]+", text))
    vocab = {w: chat[w] * 20 + news[w] for w in sorted(chat | news) if len(w) > 1 and (chat[w] >= 3 or news[w] >= 3)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vocab.json").write_text(json.dumps(vocab))
    use_vocabulary(OUT / "vocab.json")


def balanced(val) -> np.ndarray:
    """Row numbers in which short game chat counts as much as the far more numerous news comments."""
    game, news = (np.flatnonzero(val["source"] == s) for s in ("game_template", "civil"))
    return np.concatenate([news, np.resize(game, len(news))])


def validate(val, p) -> dict:
    toxic = [average_precision_score(val["toxic"][m], p[m, 0]) for m in (val["source"] == s for s in ("civil", "game_template"))]
    return {"toxic": float(np.mean(toxic)), "scam": average_precision_score(val["scam"], p[:, 1])}


def fit_calibration(val, p) -> dict:
    rows = balanced(val)
    return {"toxic": calibration.fit(val["toxic"].to_numpy()[rows], p[rows, 0]), "scam": calibration.fit(val["scam"], p[:, 1])}


def measure(predict, ab) -> dict:
    """Scores at 0.5 after calibration, plus blocking and review rates, on data this model never trained on."""
    def fixed(texts):
        p = predict(texts)
        return np.column_stack([calibration.apply(p[:, i], ab[l]) for i, l in enumerate(LABELS)])

    _, _, test, _ = load()
    p, out = fixed(test["text"].tolist()), {}
    for i, l in enumerate(LABELS):
        m = masks(test, l)["test"].to_numpy()
        out[l] = score(test[l][m], p[m, i] >= 0.5, p[m, i])
    conda = test["source"] == "conda"
    safe = (conda & (test["toxic"] == 0)).to_numpy()
    out["conda_safe_flagged_for_review"] = round(float((p[safe, 0] >= POLICY["toxic"]["review"]).mean()), 3)
    out["conda_toxic_flagged_for_review"] = round(float((p[(conda & (test["toxic"] == 1)).to_numpy(), 0] >= POLICY["toxic"]["review"]).mean()), 3)
    blocked, toxic = conda.to_numpy() & (p[:, 0] >= POLICY["toxic"]["block"]), test["toxic"].to_numpy()
    out["conda_blocked"] = {"n": int(blocked.sum()), "really_toxic": round(float(toxic[blocked].mean()), 3) if blocked.any() else None}
    for name in ("challenge", "challenge_v2"):
        d = pd.read_csv(ROOT / f"data/handwritten/{name}.csv")
        right = ((fixed(d["text"].map(clean).tolist()) >= 0.5) == d[list(LABELS)].to_numpy(bool)).all(axis=1)
        out[name] = {c: f"{int(right[i].sum())}/{len(i)}" for c, i in d.groupby("category").indices.items()}
    out["v3"] = evaluate_v3(fixed, dict.fromkeys(LABELS, 0.5))["by_category"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", choices=BASES, default=["electra-small"])
    ap.add_argument("--epochs", type=int, default=4)
    a = ap.parse_args()
    train, val = build()
    build_vocabulary(train)
    # Chat and scam rows are few, so they are repeated instead of training longer on everything,
    # which made the model overconfident.
    rare = train[train["source"].isin(["game_template", "synthetic"])]
    train = pd.concat([train] + [rare] * 3, ignore_index=True)
    train["text"] = train["text"].map(decode)
    for key in a.base:
        base, revision, lr = BASES[key]
        best, history, model, tok, predict = train_model(
            train, 1, a.epochs, 64, lr, True, lambda f: validate(val, f(val["text"].tolist())), base, revision, smooth=0.05)
        p = predict(val["text"].tolist())
        ab = fit_calibration(val, p)
        folder = OUT / key
        model.save_pretrained(folder)
        tok.save_pretrained(folder)
        result = {"base": base, "parameters_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
                  "validation": round(best, 4), "history": history, "measured": measure(predict, ab)}
        (ROOT / f"reports/public_{key}.json").write_text(json.dumps(result, indent=2))
        print(key, json.dumps(result), flush=True)
        del model, predict
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
