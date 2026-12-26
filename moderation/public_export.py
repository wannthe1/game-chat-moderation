"""Shrink the chosen public model to 8 bits and write everything the browser demo needs into docs/model/.

Run: python -m moderation.public_export --base electra-small
"""
import argparse
import hashlib
import json
import shutil

import onnx
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import ROOT
from .decode import use_vocabulary
from .evaluate import LABELS
from .export import convert, in_batches, latency_ms
from .public_data import build
from .public_model import OUT, POLICY, fit_calibration, measure, validate
from .scorer import Scorer

DOCS = ROOT / "docs/model"
LIMITS = ("This is a smaller demo model, trained only on data that is free to share. On real Dota 2 chat it flags about 55% of toxic "
          "messages, against 85% for the project's main model, and about 1 in 5 of the messages it blocks are harmless. "
          "It misses sarcasm and many game insults, and it only understands English.")


def without_debug_info(path) -> bytes:
    """The exporter records source code paths, including this computer's user name. Drop them before sharing."""
    model = onnx.load(path)
    for item in [model, model.graph, *model.graph.node, *model.graph.value_info, *model.graph.input, *model.graph.output,
                 *model.graph.initializer, *model.functions, *(n for f in model.functions for n in f.node)]:
        item.ClearField("metadata_props")
        item.ClearField("doc_string")
    return model.SerializeToString()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="electra-small")
    a = ap.parse_args()
    use_vocabulary(OUT / "vocab.json")
    source, serving = OUT / a.base, OUT / "serving"
    serving.mkdir(exist_ok=True)
    convert(AutoModelForSequenceClassification.from_pretrained(source), AutoTokenizer.from_pretrained(source), serving)
    shutil.copy(source / "tokenizer.json", serving)
    (serving / "calibration.json").write_text("{}")

    _, val = build()
    scorer = Scorer(serving, "int8.onnx")
    predict = lambda texts: in_batches(scorer.raw, texts)
    p = predict(val["text"].tolist())
    ab = fit_calibration(val, p)  # fitted on the 8-bit model, the one visitors run
    (serving / "calibration.json").write_text(json.dumps(ab))
    result = {"base": a.base, "validation": {k: round(float(v), 4) for k, v in validate(val, p).items()},
              "latency_ms_python_cpu": latency_ms(scorer, val["text"].tolist()[:200]), "measured": measure(predict, ab)}
    (ROOT / "reports/public_demo.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))

    DOCS.mkdir(parents=True, exist_ok=True)
    model = without_debug_info(serving / "int8.onnx")
    (DOCS / "model.onnx").write_bytes(model)
    shutil.copy(OUT / "vocab.json", DOCS / "vocab.json")
    pieces = json.loads((source / "tokenizer.json").read_text(encoding="utf8"))["model"]["vocab"]
    (DOCS / "wordpieces.json").write_text(json.dumps(sorted(pieces, key=pieces.get), ensure_ascii=False), encoding="utf8")
    (DOCS / "config.json").write_text(json.dumps({
        "base": a.base, "calibration": {l: ab[l] for l in LABELS}, "policy": POLICY, "limits": LIMITS,
        "model_bytes": len(model), "model_sha256": hashlib.sha256(model).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
