"""Measure a running API on held-out test data: decisions and response time.

Start the server first, with MODERATION_DB set to a throwaway file such as data/check.db.
Otherwise thousands of test messages end up in your real review queue.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from .build_data import ROOT
from .evaluate import load

URL = "http://127.0.0.1:8000"


def main():
    _, _, test, _ = load()
    report = {}
    with httpx.Client(base_url=URL, timeout=30) as http:
        texts = test["text"].tolist()
        actions = []
        for i in range(0, len(texts), 64):
            r = http.post("/moderate/batch", json={"texts": [t[:500] for t in texts[i:i + 64]]})
            actions += [d["action"] for d in r.raise_for_status().json()]
        test["action"] = actions
        kind = np.where(test["toxic"] == 1, "toxic", np.where(test["scam"] == 1, "scam", "safe"))
        kind = pd.Series(kind).where(test["source"] == "conda", kind + " (synthetic)")
        report["decisions"] = {k: g["action"].value_counts().to_dict() for k, g in test.groupby(kind.to_numpy())}

        def timed(text):
            start = time.perf_counter()
            http.post("/moderate", json={"text": text[:500]}).raise_for_status()
            return (time.perf_counter() - start) * 1000

        sample = test["text"].sample(400, random_state=0).tolist()
        for users in (1, 8):
            start = time.perf_counter()
            with ThreadPoolExecutor(users) as pool:
                ms = list(pool.map(timed, sample))
            report[f"{users}_at_once"] = {"p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
                                          "messages_per_second": round(len(sample) / (time.perf_counter() - start))}
    print(json.dumps(report, indent=2))
    (ROOT / "reports/api.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
