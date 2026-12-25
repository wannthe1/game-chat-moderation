import sqlite3
import time

import pytest

from moderation.store import DAY, RETENTION_DAYS, Store


def row(action="review", text="some words", age_days=0.0):
    return {"text": text, "read_as": text, "action": action, "reasons": [] if action == "allow" else ["toxic"],
            "scores": {"toxic": 0.5, "scam": 0.0}, "created": time.time() - age_days * DAY}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def test_allowed_text_is_never_written(store):
    store.add([row("allow", "private words")])
    assert b"private words" not in b"".join(p.read_bytes() for p in store.path.parent.iterdir())
    assert store.stats(7)["totals"]["checked"] == 1


def test_old_text_is_wiped_but_counts_stay(store):
    store.add([row(text="old secret", age_days=RETENTION_DAYS + 1), row(text="recent")])
    assert [i["text"] for i in store.queue("review")] == ["recent"]
    store.purge()
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT text FROM messages ORDER BY created").fetchall() == [(None,), ("recent",)]
    assert store.stats(90)["totals"]["review"] == 2
    assert not store.judge(1, "allow")


def test_stats_count_wrong_blocks(store):
    store.add([row("block"), row("block"), row("review"), row("allow")])
    for item, verdict in zip(store.queue("blocked"), ("allow", "toxic")):
        store.judge(item["id"], verdict)
    s = store.stats(7)
    assert s["totals"] == {"checked": 4, "review": 1, "blocked": 2, "blocks_checked": 2, "blocks_wrong": 1}
    assert s["waiting"] == {"review": 1, "blocked": 0}
    assert len(s["daily"]) == 7 and s["daily"][-1]["checked"] == 4
