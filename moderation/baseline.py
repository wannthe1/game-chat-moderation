"""Train TF-IDF + logistic regression and compare it with a simple word list."""
import json
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from .build_data import ROOT
from .evaluate import LABELS, evaluate, evaluate_robustness, load, masks, score

WORDS = {
    "toxic": r"\b(?:noob|idiot|stupid|trash|garbage|loser|useless|fuck\w*|shit\w*|bitch|uninstall|retard\w*|ez)\b",
    "scam": r"\b(?:free|password|claim|giveaway|generator|double|login|urltoken)\b",
}


def train_one(train: pd.DataFrame, label: str):
    model = make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"\S+"),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True),
        ),
        # "balanced" gives the rare class more weight.
        LogisticRegression(alpha=0.5, class_weight="balanced", max_iter=1000),
    )
    return model.fit(train["text"], train[label])


def main():
    train, val, test, challenge = load()
    with ThreadPoolExecutor(2) as pool:
        models = dict(zip(LABELS, pool.map(lambda l: train_one(train, l), LABELS)))

    def predict(texts):
        return np.column_stack([models[l].predict_proba(texts)[:, 1] for l in LABELS])

    report, thresholds, mistakes = evaluate(predict, val, test, challenge)

    words = {}
    for label in LABELS:
        parts = {n: test[m] for n, m in masks(test, label).items()} | {"handwritten": challenge}
        words[label] = {n: score(d[label], d["text"].str.contains(WORDS[label])) for n, d in parts.items()}

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports/baseline.json").write_text(json.dumps({"word_list": words, "tfidf_logreg": report,
                                                             "robustness": evaluate_robustness(predict, val, test, thresholds)}, indent=2))
    mistakes.to_csv(ROOT / "reports/baseline_mistakes.csv", index=False)
    joblib.dump({"models": models, "thresholds": thresholds}, ROOT / "models/baseline.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
