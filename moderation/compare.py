"""Print result tables for every model. DistilBERT cells: mean (min-max) over seeds."""
import json

from .build_data import ROOT
from .evaluate import LABELS

VARIANTS = {"DistilBERT": "distilbert", "+ disguised training data": "distilbert_robust",
            "+ identity data + decoder": "distilbert_identity"}


def spread(values) -> str:
    return f"{sum(values) / len(values):.3f} ({min(values):.3f}-{max(values):.3f})"


def row(name, base, runs, get):
    print(f"| {name} | {base} | " + " | ".join(spread([get(r) for r in rs]) for rs in runs) + " |")


def main():
    read = lambda n: json.loads((ROOT / f"reports/{n}.json").read_text())
    base = read("baseline")
    runs = [read(f)["runs"] for f in VARIANTS.values()]
    rob, head = base["robustness"], " | ".join(VARIANTS)
    line = "|---" * (2 + len(VARIANTS)) + "|"

    print(f"| Validation PR-AUC (used to choose a model) | {head} |\n" + "|---" * (1 + len(VARIANTS)) + "|")
    for l in LABELS:  # each run's saved epoch
        best = [[max(r["history"], key=lambda h: h["toxic"] + h["scam"])[l] for r in rs] for rs in runs]
        print(f"| {l} | " + " | ".join(map(spread, best)) + " |")

    for m in ("f1", "precision", "recall", "pr_auc"):
        print(f"\n| {m} | Baseline | {head} |\n{line}")
        for l in LABELS:
            for part in base["word_list"][l]:
                row(f"{l}: {part}", base["tfidf_logreg"][l][part][m], runs, lambda r: r["report"][l][part][m])
            row(f"{l}: challenge_v2", rob["v2"][l][m], runs, lambda r: r["robustness"]["v2"][l][m])

    print(f"\n| Real identity comments, calibration | Baseline | {head} |\n{line}")
    for k in ("false_alarm_rate", "recall"):
        row(f"identity {k}", rob["civil_identity"][k], runs, lambda r: r["robustness"]["civil_identity"][k])
    for l in LABELS:
        for k in ("error_before", "error_after"):
            row(f"{l} {k}", rob["calibration"][l][k], runs, lambda r: r["robustness"]["calibration"][l][k])

    for title, b, get in (("v2", rob["v2_by_category"], lambda r: r["robustness"]["v2_by_category"]),
                          ("v1", base["tfidf_logreg"]["handwritten_by_category"], lambda r: r["report"]["handwritten_by_category"])):
        print(f"\n| {title} category, each seed | Baseline | {head} |\n{line}")
        for c in b:
            print(f"| {c} | {b[c]} | " + " | ".join(", ".join(get(r)[c] for r in rs) for rs in runs) + " |")

    print("\n| v3 fresh disguises, each seed | Baseline | Decoder off | Decoder on |\n|---|---|---|---|")
    for c, b in rob["v3"]["by_category"].items():
        off, on = (", ".join(r["robustness"][k]["by_category"][c] for r in runs[-1]) for k in ("v3_no_decoder", "v3"))
        print(f"| {c} | {b} | {off} | {on} |")


if __name__ == "__main__":
    main()
