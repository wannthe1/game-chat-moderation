"""Convert the trained model to ONNX, plus an 8-bit version, and compare both with the original."""
import json
import shutil
import time

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import calibration
from .evaluate import LABELS, load, masks, score, val_pr_auc
from .finetune import make_predict
from .scorer import SERVING, Scorer

SOURCE = SERVING.parent / "distilbert_identity"


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def convert(model, tok, folder=SERVING):
    enc = tok(["hello there team", "gg"], padding=True, return_tensors="pt")
    batch, length = torch.export.Dim("batch"), torch.export.Dim("length", max=512)
    dims = {"input_ids": {0: batch, 1: length}, "attention_mask": {0: batch, 1: length}}
    torch.onnx.export(Logits(model).eval(), (enc["input_ids"], enc["attention_mask"]), str(folder / "full.onnx"),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_shapes=dims, dynamo=True, external_data=False, verbose=False)
    quantize_dynamic(str(folder / "full.onnx"), str(folder / "int8.onnx"), weight_type=QuantType.QInt8, per_channel=True,
                     reduce_range=True)  # without this, CPUs lacking VNNI overflow and F1 drops to 0


def in_batches(fn, texts, size=64):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), len(LABELS)))
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        out[idx] = fn([texts[j] for j in idx])
    return out


def latency_ms(scorer, texts) -> dict:
    scorer.raw(texts[:5])  # warm up
    times = []
    for t in texts:
        start = time.perf_counter()
        scorer.raw([t])
        times.append((time.perf_counter() - start) * 1000)
    return {"p50": round(float(np.percentile(times, 50)), 1), "p95": round(float(np.percentile(times, 95)), 1)}


def main():
    SERVING.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(SOURCE)
    tok = AutoTokenizer.from_pretrained(SOURCE)
    convert(model, tok)
    shutil.copy(SOURCE / "tokenizer.json", SERVING)
    (SERVING / "calibration.json").write_text("{}")

    _, val, test, _ = load()
    vt, tt = val["text"].tolist(), test["text"].tolist()
    predict = make_predict(model.to("cuda" if torch.cuda.is_available() else "cpu"), tok, decoding=True)
    runs = {"original": (predict(vt), predict(tt), None)}
    for name in ("full", "int8"):
        s = Scorer(model=f"{name}.onnx")
        runs[name] = (in_batches(s.raw, vt), in_batches(s.raw, tt), s)
    report = {}
    for name, (pv, pt, s) in runs.items():
        r = report[name] = {"val_pr_auc": {k: round(float(v), 4) for k, v in val_pr_auc(val, pv).items()}, "test_f1": {}}
        for i, l in enumerate(LABELS):
            v, t = masks(val, l)["test"].to_numpy(), masks(test, l)["test"].to_numpy()
            ab = calibration.fit(val[l][v], pv[v, i])
            cut = json.loads((SOURCE / "thresholds.json").read_text())["thresholds"][l]
            r["test_f1"][l] = score(test[l][t], pt[t, i] >= cut)["f1"]
            r.setdefault("calibration", {})[l] = ab
        if s:
            r["max_score_gap"] = round(float(np.abs(pt - runs["original"][1]).max()), 4)
            r["size_mb"] = round((SERVING / f"{name}.onnx").stat().st_size / 1e6, 1)
            r["latency_ms"] = latency_ms(s, tt[:300])
    # The full-precision model is served: int8 saves about 5 ms but ranks scams worse.
    (SERVING / "calibration.json").write_text(json.dumps(report["full"]["calibration"]))
    print(json.dumps(report, indent=1))
    (SERVING.parent.parent / "reports/export.json").write_text(json.dumps(report, indent=2))
    np.savez(SERVING / "val_scores.npz", **{n: r[0] for n, r in runs.items()})


if __name__ == "__main__":
    main()
