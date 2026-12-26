"""The browser demo repeats some Python code in JavaScript. Both must give the same answers."""
import json
import random
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from moderation import ROOT, calibration, decode as decode_module
from moderation.public_data import build, game_chat
from moderation.text import clean

MODEL = ROOT / "docs/model"
needs_node = pytest.mark.skipif(not shutil.which("node") or not (MODEL / "config.json").exists(), reason="needs Node.js and the exported demo")
ODD = ["", "   ", "visit HTTPS://Evil.example/x?y=1 now", "go to site.com/abc, ok", "élan.com ñ.gg", "ＦＲＥＥ　ｒｏｂｕｘ", "n\u200bo\u200bob", "$$$ ca$h $&", "$1 $` f.r.e.e",
       "1d10t!!!", "n o o b t e a m", "l.o.s.e.r", "st*pid", "****", "a*b", "gr8 m8 5v5", "tower-dive", "fr.ee sk.ins", "héllo wörld", "你好 noob", "😀😀😀😀😀 gg", "İstanbul", "x" * 300, "a b c d e", "what a l000ser", "tr444sh", "n000b", "g000d", "l33t", "4vs5",
       "[SEPA] [SEP] [CLS]", "tab\tnew\nline", "((loser))", "\"tr4sh\"", "1 2 3 4", "5tup1d id!ot b!tch", "constructor __proto__ t0String", "k y s", "p-a-t-h-e-t-i-c", "f_u_c_k", "½ ² ①", "ß ŉ ﬁ"]


@needs_node
def test_browser_code_matches_python():
    tokenizers = pytest.importorskip("tokenizers")
    texts = ODD + [r["text"] for r in game_chat()][::9]
    rng = random.Random(4)
    alphabet = "abeilost 0134578@$!*._-,'\"()é你😀"
    texts += ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 30))) for _ in range(3000)]
    if (ROOT / "data/raw/civil/test.parquet").exists():
        texts += pd.read_parquet(ROOT / "data/raw/civil/test.parquet", columns=["text"])["text"].iloc[:3000].tolist()
    logits, ab = np.linspace(-20, 20, 41), [0.9, -1.0]
    out = subprocess.run(["node", ROOT / "tests/browser_engine.mjs"], input=json.dumps({"texts": texts, "logits": logits.tolist(), "ab": ab}),
                         capture_output=True, encoding="utf8", check=True)
    got = json.loads(out.stdout)

    pieces = {p: i for i, p in enumerate(json.loads((MODEL / "wordpieces.json").read_text(encoding="utf8")))}
    tok = tokenizers.BertWordPieceTokenizer(vocab=pieces, lowercase=True)
    tok.enable_truncation(512)
    before = decode_module.VOCAB_FILE
    decode_module.use_vocabulary(MODEL / "vocab.json")
    try:
        for text, row in zip(texts, got["rows"], strict=True):
            c = clean(text)
            d = decode_module.decode(c)
            assert (row["clean"], row["decoded"], row["ids"]) == (c, d, tok.encode(d).ids), repr(text)
    finally:
        decode_module.use_vocabulary(before)
    assert np.allclose(got["calibrated"], calibration.apply(1 / (1 + np.exp(-logits)), ab), atol=1e-6)


@pytest.mark.skipif(not (ROOT / "data/raw/civil/test.parquet").exists(), reason="needs the Civil Comments files")
def test_public_training_data_has_no_conda_and_no_overlap():
    train, val = build()
    assert set(train["source"]) | set(val["source"]) == {"civil", "synthetic", "game_template", "identity_template"}
    assert not set(train["text"]) & set(val["text"])
    app = (ROOT / "docs/app.js").read_text(encoding="utf8")
    cases = [clean(t) for t in json.loads("[" + app.split("const CASES = [")[1].split("];")[0] + "]")]
    assert len(cases) >= 10 and not set(cases) & (set(train["text"]) | set(val["text"]))


@needs_node
def test_browser_runtime_scores_match_python():
    """The same model file must give nearly the same scores in WebAssembly as in Python."""
    ort = pytest.importorskip("onnxruntime")
    texts = [r["text"] for r in game_chat()][::25]
    pieces = json.loads((MODEL / "wordpieces.json").read_text(encoding="utf8"))
    out = subprocess.run(["node", ROOT / "tests/browser_scores.mjs", MODEL / "model.onnx"], input=json.dumps({"pieces": pieces, "texts": texts}),
                         capture_output=True, encoding="utf8", check=True)
    web = 1 / (1 + np.exp(-np.array(json.loads(out.stdout))))
    tok = pytest.importorskip("tokenizers").BertWordPieceTokenizer(vocab={p: i for i, p in enumerate(pieces)}, lowercase=True)
    session = ort.InferenceSession(str(MODEL / "model.onnx"), providers=["CPUExecutionProvider"])
    rows = []
    for t in texts:
        ids = np.array([tok.encode(t).ids], dtype=np.int64)
        rows.append(session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0])
    gap = np.abs(web - 1 / (1 + np.exp(-np.array(rows, dtype=float))))
    assert gap.mean() < 0.02 and (gap > 0.2).mean() <= 0.02


@pytest.mark.skipif(not (MODEL / "model.onnx").exists(), reason="needs the exported demo")
def test_published_model_has_no_local_paths():
    data = (MODEL / "model.onnx").read_bytes()
    assert not any(part in data for part in (b"site-packages", b"Users\\", b"/home/", b"/Users/"))
