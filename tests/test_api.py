import os
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from moderation import ROOT
from moderation.api import app, decide
from moderation.scorer import SERVING

needs_model = pytest.mark.skipif(not (SERVING / "full.onnx").exists(), reason="run python -m moderation.export first")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["MODERATION_DB"] = str(tmp_path_factory.mktemp("db") / "test.db")
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("toxic,scam,action,reasons", [
    (0.0, 0.0, "allow", []), (0.19, 0.19, "allow", []), (0.20, 0.0, "review", ["toxic"]),
    (0.90, 0.0, "block", ["toxic"]), (0.0, 0.99, "review", ["scam"]), (0.95, 0.99, "block", ["toxic", "scam"]),
])
def test_decide(toxic, scam, action, reasons):
    assert decide({"toxic": toxic, "scam": scam}) == (action, reasons)


@needs_model
def test_clear_cases(client):
    ask = lambda t: client.post("/moderate", json={"text": t}).json()
    assert ask("gg well played")["action"] == "allow"
    bad = ask("you stupid 1d10t uninstall")
    assert bad["action"] != "allow" and "toxic" in bad["reasons"] and "idiot" in bad["read_as"]
    scam = ask("fr33 r0bux log in at www.fake.example")
    assert scam["action"] != "allow" and "scam" in scam["reasons"]


@needs_model
def test_batch_matches_single(client):
    texts = ["gg", "you are trash uninstall idiot", "where is mid " * 20]
    batch = client.post("/moderate/batch", json={"texts": texts}).json()
    for text, got in zip(texts, batch, strict=True):
        one = client.post("/moderate", json={"text": text}).json()
        assert one["action"] == got["action"]
        assert one["scores"] == pytest.approx(got["scores"], abs=0.005)


@needs_model
@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "a" * 501}, {"text": 5}, {"text": None}])
def test_bad_input_is_rejected(client, body):
    assert client.post("/moderate", json=body).status_code == 422


@needs_model
@pytest.mark.parametrize("text", ["\u200b\u200b", "   ", "🎮🔥", "привет всем", "a" * 500, "1!" * 250, "a." * 250, "* " * 250])
def test_strange_input_is_handled_quickly(client, text):
    start = time.perf_counter()
    assert client.post("/moderate", json={"text": text}).status_code == 200
    assert time.perf_counter() - start < 1


def test_api_does_not_need_training_libraries():
    code = "import sys, moderation.api; print([m for m in ('torch','transformers','pandas','sklearn','scipy') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip() == "[]"


@needs_model
def test_review_flow(client):
    text = "<img src=x onerror=alert(1)> fr33 r0bux log in at www.fake.example"
    client.post("/moderate", json={"text": text})
    item = client.get("/api/queue").json()[0]
    assert item["text"] == text
    url = f"/api/messages/{item['id']}/verdict"
    assert client.put(url, json={"verdict": "scam"}).status_code == 204
    assert item["id"] not in [i["id"] for i in client.get("/api/queue").json()]
    assert client.get("/api/queue?view=done").json()[0]["verdict"] == "scam"
    assert '"scam": 1' in client.get("/api/export").text
    assert client.put(url, json={"verdict": None}).status_code == 204  # undo
    assert client.get("/api/queue").json()[0]["id"] == item["id"]
    assert client.put(url, json={"verdict": "nope"}).status_code == 422
    assert client.put("/api/messages/999999/verdict", json={"verdict": "allow"}).status_code == 404


@needs_model
def test_other_hosts_are_refused(client):
    assert client.get("/api/queue", headers={"host": "evil.example"}).status_code == 400
