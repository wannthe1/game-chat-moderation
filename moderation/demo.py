"""Fill data/demo.db with example traffic so the dashboard can be tried without players.

Messages come from the hand-written tests and synthetic scams, never from CONDA. The model's
scores are real; the dates and the moderator decisions are simulated.
Run: python -m moderation.demo    then start the API with MODERATION_DB=data/demo.db
"""
import csv
import random
import time

from . import ROOT
from .api import decide
from .decode import decode
from .scorer import LABELS, Scorer
from .scam_data import generate
from .store import DAY, Store
from .text import clean

NORMAL = ["gg", "wp all", "ty", "where are you", "push top", "need heal", "nice one", "brb 2 min", "one more game?", "lol",
          "good luck", "wait for me", "my ping is bad", "boss spawns in 30s", "anyone want to party up", "great shot", "sorry my fault",
          "how do i craft this", "go left", "defend the base", "im lvl 40 now", "see you tomorrow", "thanks for the help"]


def main():
    path = ROOT / "data/demo.db"
    for suffix in ("", "-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)
    rng = random.Random(3)
    truth = {}
    for name in ("challenge", "challenge_v2", "challenge_v3_disguise"):
        with open(ROOT / f"data/handwritten/{name}.csv", encoding="utf-8") as f:
            truth |= {r["text"]: "toxic" if r["toxic"] == "1" else "scam" if r["scam"] == "1" else "allow" for r in csv.DictReader(f)}
    for r in rng.sample([r for r in generate() if r["split"] == "test"], 60):
        truth[r["text"]] = "scam" if r["scam"] else "allow"
    texts = list(truth) + rng.choices(NORMAL, k=1800)
    now = time.time()
    rows = []
    for text, p in zip(texts, Scorer().score(texts)):
        scores = {label: round(float(v), 3) for label, v in zip(LABELS, p)}
        action, reasons = decide(scores)
        rows.append(dict(text=text, read_as=decode(clean(text)), action=action, reasons=reasons, scores=scores,
                         created=now - rng.random() * 7 * DAY))
    store = Store(path)
    store.add(sorted(rows, key=lambda r: r["created"]))
    for item in store.queue("review", 1000) + store.queue("blocked", 1000):
        if item["created"] < now - 1.5 * DAY:  # older messages were already handled
            store.judge(item["id"], truth.get(item["text"], "allow"))
    with store._db() as db:
        db.execute("INSERT INTO meta VALUES ('demo', '1')")
    print(store.stats(7)["totals"], store.stats(7)["waiting"])


if __name__ == "__main__":
    main()
