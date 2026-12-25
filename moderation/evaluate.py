"""One scoring routine for every model, so comparisons are fair."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_recall_fscore_support

from . import calibration
from .build_data import OUT, ROOT
from .text import clean

LABELS = ("toxic", "scam")


def load():
    df = pd.read_csv(OUT, keep_default_na=False)
    challenge = pd.read_csv(ROOT / "data/handwritten/challenge.csv")
    challenge["text"] = challenge["text"].map(clean)
    train, val, test = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    return train, val, test, challenge


def best_threshold(y, p) -> float:
    precision, recall, cuts = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(cuts[f1[:-1].argmax()])


def score(y, flagged, p=None) -> dict:
    pr, rc, f1, _ = precision_recall_fscore_support(y, flagged, average="binary", zero_division=0)
    out = dict(n=len(y), positives=int(sum(y)), precision=pr, recall=rc, f1=f1)
    if p is not None:
        out["pr_auc"] = average_precision_score(y, p)
    return {k: round(float(v), 3) if isinstance(v, float) else v for k, v in out.items()}


def masks(df: pd.DataFrame, label: str) -> dict:
    """Toxicity is scored on real chat only; easy synthetic rows would flatter it."""
    if label == "toxic":
        real = df["source"] == "conda"
        return {"test": real, "test_unseen_text": real & ~df["seen_in_train"]}
    return {"test": df["source"] != "", "test_synthetic_only": df["source"] == "synthetic"}


def val_pr_auc(val: pd.DataFrame, probs: np.ndarray) -> dict:
    out = {}
    for i, label in enumerate(LABELS):
        m = masks(val, label)["test"].to_numpy()
        out[label] = average_precision_score(val[label][m], probs[m, i])
    return out


def evaluate(predict, val, test, challenge):
    """`predict(list of texts)` returns an array with one column per label.

    Returns the report, the thresholds and the challenge rows the model got wrong.
    """
    p_val, p_test, p_ch = (predict(d["text"].tolist()) for d in (val, test, challenge))
    challenge = challenge.copy()
    report, thresholds = {}, {}
    wrong = np.zeros(len(challenge), dtype=bool)
    for i, label in enumerate(LABELS):
        v = masks(val, label)["test"].to_numpy()
        # Thresholds come from validation data, never from test data.
        cut = thresholds[label] = best_threshold(val[label][v], p_val[v, i])
        report[label] = {"threshold": round(cut, 3)}
        for name, m in masks(test, label).items():
            m = m.to_numpy()
            report[label][name] = score(test[label][m], p_test[m, i] >= cut, p_test[m, i])
        flag = p_ch[:, i] >= cut
        report[label]["handwritten"] = score(challenge[label], flag, p_ch[:, i])
        challenge[f"{label}_p"] = p_ch[:, i].round(3)
        challenge[f"{label}_flag"] = flag
        wrong |= flag != challenge[label].astype(bool).to_numpy()
    report["handwritten_by_category"] = {
        c: f"{int((~wrong[idx]).sum())}/{len(idx)}" for c, idx in challenge.groupby("category").indices.items()}
    return report, thresholds, challenge[wrong]


def evaluate_v3(predict, thresholds) -> dict:
    """Fresh disguised-spelling set, written before the decoder existed."""
    v3 = pd.read_csv(ROOT / "data/handwritten/challenge_v3_disguise.csv")
    p = predict(v3["text"].map(clean).tolist())
    flags = np.column_stack([p[:, i] >= thresholds[l] for i, l in enumerate(LABELS)])
    right = (flags == v3[list(LABELS)].to_numpy(bool)).all(axis=1)
    return {"by_category": {c: f"{int(right[i].sum())}/{len(i)}" for c, i in v3.groupby("category").indices.items()},
            "wrong": v3["text"][~right].tolist()}


def evaluate_robustness(predict, val, test, thresholds) -> dict:
    """New hand-written set, real identity mentions, and calibration before and after."""
    from .robust_data import load_civil

    out = {}
    v2 = pd.read_csv(ROOT / "data/handwritten/challenge_v2.csv")
    p = predict(v2["text"].map(clean).tolist())
    flags = np.column_stack([p[:, i] >= thresholds[l] for i, l in enumerate(LABELS)])
    out["v2"] = {l: score(v2[l], flags[:, i], p[:, i]) for i, l in enumerate(LABELS)}
    right = (flags == v2[list(LABELS)].to_numpy(bool)).all(axis=1)
    out["v2_by_category"] = {c: f"{int(right[i].sum())}/{len(i)}" for c, i in v2.groupby("category").indices.items()}
    out["v2_wrong"] = v2["text"][~right].tolist()

    out["v3"] = evaluate_v3(predict, thresholds)
    civil = load_civil()
    civil = civil[civil["split"] == "test"]
    pc = predict(civil["text"].tolist())[:, 0]
    y = civil["toxic"].to_numpy()
    out["civil_identity"] = {
        "safe_n": int((y == 0).sum()), "false_alarm_rate": round(float((pc[y == 0] >= thresholds["toxic"]).mean()), 3),
        "toxic_n": int(y.sum()), "recall": round(float((pc[y == 1] >= thresholds["toxic"]).mean()), 3)}

    p_val, p_test = predict(val["text"].tolist()), predict(test["text"].tolist())
    out["calibration"] = {}
    for i, l in enumerate(LABELS):
        v, t = masks(val, l)["test"].to_numpy(), masks(test, l)["test"].to_numpy()
        ab = calibration.fit(val[l][v], p_val[v, i])
        out["calibration"][l] = {
            "a": ab[0], "b": ab[1],
            "threshold": round(float(calibration.apply(thresholds[l], ab)), 3),
            "error_before": round(calibration.error(test[l][t], p_test[t, i]), 4),
            "error_after": round(calibration.error(test[l][t], calibration.apply(p_test[t, i], ab)), 4)}
    return out
