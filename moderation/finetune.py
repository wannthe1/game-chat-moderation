"""Fine-tune DistilBERT with one output per label (a message can be toxic AND a scam)."""
import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .build_data import ROOT
from .decode import decode
from .evaluate import LABELS, evaluate, evaluate_robustness, evaluate_v3, load, val_pr_auc
from .robust_data import robust_train

BASE = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"  # pinned so results can be reproduced
MAX_LEN = 96
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def batches(lengths, size, rng):
    """Random batches of similar-length messages: less padding, faster training."""
    order = rng.permutation(len(lengths))
    out = []
    for i in range(0, len(order), size * 50):
        chunk = sorted(order[i:i + size * 50], key=lambda j: lengths[j])
        out += [chunk[j:j + size] for j in range(0, len(chunk), size)]
    return [out[i] for i in rng.permutation(len(out))]


def make_predict(model, tok, size=256, decoding=False):
    @torch.inference_mode()
    def predict(texts):
        model.eval()
        if decoding:
            texts = [decode(t) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        probs = np.zeros((len(texts), len(LABELS)))
        for i in range(0, len(order), size):
            idx = order[i:i + size]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
            with torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
                logits = model(**enc.to(DEVICE)).logits
            probs[idx] = logits.float().sigmoid().cpu().numpy()
        return probs
    return predict


def run(seed, epochs, size, lr, limit=None, variant="base"):
    train, val, test, challenge = load()
    decoding = variant == "identity"
    if variant != "base":
        train = robust_train(train, disguised=variant == "robust")
    if decoding:
        train["text"] = train["text"].map(decode)
    if limit:
        train = train.sample(limit, random_state=0).reset_index(drop=True)
    best, history, model, tok, predict = train_model(
        train, seed, epochs, size, lr, decoding, lambda predict: val_pr_auc(val, predict(val["text"].tolist())))
    report, thresholds, mistakes = evaluate(predict, val, test, challenge)
    robustness = evaluate_robustness(predict, val, test, thresholds)
    if decoding:  # same model with the decoder switched off, to isolate its effect
        robustness["v3_no_decoder"] = evaluate_v3(make_predict(model, tok), thresholds)
    return dict(seed=seed, val=best, history=history, report=report, thresholds=thresholds,
                robustness=robustness), mistakes, model, tok


def train_model(train, seed, epochs, size, lr, decoding, validate, base=BASE, revision=REVISION, smooth=0.0):
    """Train on `train` and keep the epoch with the best `validate(predict)` average.

    `smooth` softens the 0/1 answers a little, which stops a model from becoming certain about everything.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, revision=revision, num_labels=len(LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}).to(DEVICE)
    ids = tok(train["text"].tolist(), truncation=True, max_length=MAX_LEN)["input_ids"]
    lengths = [len(x) for x in ids]
    y = torch.tensor(train[list(LABELS)].to_numpy(), dtype=torch.float32)
    # Rare labels count for more; the square root keeps this from over-flagging.
    weight = ((len(y) - y.sum(0)) / y.sum(0).clamp(min=1)).sqrt().to(DEVICE)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=DEVICE == "cuda")
    steps = epochs * -(-len(ids) // size)
    sched = get_linear_schedule_with_warmup(opt, int(steps * 0.1), steps)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    predict = make_predict(model, tok, decoding=decoding)

    best, best_state, history, start = -1.0, None, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for idx in batches(lengths, size, rng):
            enc = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt").to(DEVICE)
            with torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            loss = loss_fn(logits.float(), y[idx].to(DEVICE) * (1 - smooth) + smooth / 2)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, count = total + loss.item(), count + 1
        auc = validate(predict)
        mean = float(np.mean(list(auc.values())))
        history.append({"epoch": epoch, "loss": round(total / count, 4), **{k: round(float(v), 4) for k, v in auc.items()}})
        print(f"seed {seed}", history[-1], f"{time.time() - start:.0f}s", flush=True)
        if mean > best:  # keep the epoch that does best on validation data
            best, best_state = mean, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best, history, model, tok, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--limit", type=int, help="use only N training rows and save nothing (quick check)")
    ap.add_argument("--variant", choices=["base", "robust", "identity"], default="base",
                    help="robust: identity + disguised training data; identity: identity data + spelling decoder")
    a = ap.parse_args()
    name = "distilbert" if a.variant == "base" else f"distilbert_{a.variant}"
    results, best = [], -1.0
    for seed in a.seeds:
        result, mistakes, model, tok = run(seed, a.epochs, a.batch_size, a.lr, a.limit, a.variant)
        results.append(result)
        if a.limit:
            print(json.dumps(result["report"]["toxic"]["test"]), json.dumps(result["robustness"]["calibration"]))
        elif result["val"] > best:  # the saved model is chosen on validation, not test
            best = result["val"]
            out = ROOT / "models" / name
            model.save_pretrained(out)
            tok.save_pretrained(out)
            (out / "thresholds.json").write_text(json.dumps({"thresholds": result["thresholds"], "calibration": result["robustness"]["calibration"]}, indent=2))
            mistakes.to_csv(ROOT / f"reports/{name}_mistakes.csv", index=False)
        if not a.limit:
            summary = {"settings": vars(a), "saved_seed": max(results, key=lambda r: r["val"])["seed"], "runs": results}
            (ROOT / f"reports/{name}.json").write_text(json.dumps(summary, indent=2))
        del model
        torch.cuda.empty_cache()
    if DEVICE == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
