import numpy as np
import pandas as pd

from moderation.evaluate import best_threshold, evaluate
from moderation.finetune import batches


def test_batches_use_every_message_once():
    lengths = list(np.random.default_rng(0).integers(1, 90, 1003))
    out = batches(lengths, 32, np.random.default_rng(1))
    assert sorted(i for b in out for i in b) == list(range(1003))
    assert max(map(len, out)) <= 32


def test_best_threshold_separates_clean_data():
    assert best_threshold([0, 0, 1, 1], np.array([0.1, 0.3, 0.7, 0.9])) == 0.7


def test_perfect_model_scores_one_and_has_no_mistakes():
    df = pd.DataFrame({"text": ["a", "b", "c"], "toxic": [1, 0, 0], "scam": [0, 1, 0],
                       "source": "conda", "seen_in_train": False, "category": "x"})
    df.loc[1, "source"] = "synthetic"
    truth = dict(zip(df["text"], df[["toxic", "scam"]].to_numpy(float)))
    report, _, wrong = evaluate(lambda t: np.array([truth[x] for x in t]), df, df, df)
    assert report["toxic"]["test"]["f1"] == report["scam"]["test"]["f1"] == 1.0
    assert wrong.empty
