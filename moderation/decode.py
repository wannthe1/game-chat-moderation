"""Undo filter-dodging spelling before the model reads a message: "tr4sh" -> "trash".

A word is only changed when the result is a known word, so "gr8", "5v5" and names survive.
"""
import functools
import itertools
import json
import re
from collections import Counter

from . import ROOT
from .text import clean

VOCAB_FILE = ROOT / "models/vocab.json"
SWAPS = {"0": "o", "1": "il", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "9": "g", "@": "a", "$": "s", "!": "i"}
SPACED = re.compile(r"(?<!\S)\S(?:[ ._\-]+[^\s._\-](?![^\s._\-])){2,}")
EDGE = ".,?!:;\"'()"


def build_vocab() -> dict[str, int]:
    """Count words in training chat and in the Civil Comments part used for training."""
    import pandas as pd  # not needed when serving

    from .build_data import OUT

    df = pd.read_csv(OUT, keep_default_na=False)
    chat, news = Counter(), Counter()
    for t in df.loc[df["split"] == "train", "text"]:
        chat.update(re.findall(r"[a-z]+", t))
    for t in pd.read_parquet(ROOT / "data/raw/civil/validation.parquet", columns=["text"])["text"]:
        news.update(re.findall(r"[a-z]+", clean(t)))
    vocab = {w: chat[w] * 20 + news[w] for w in chat | news if len(w) > 1 and (chat[w] >= 3 or news[w] >= 5)}
    VOCAB_FILE.write_text(json.dumps(vocab))
    vocabulary.cache_clear()
    return vocab


@functools.lru_cache(maxsize=1)
def vocabulary() -> dict[str, int]:
    return json.loads(VOCAB_FILE.read_text())


def use_vocabulary(path) -> None:
    """Read known words from another file. The public demo has its own list, without CONDA words."""
    global VOCAB_FILE
    VOCAB_FILE = path
    vocabulary.cache_clear()
    _by_length.cache_clear()


@functools.lru_cache(maxsize=1)
def _by_length() -> dict[int, list[str]]:
    out = {}
    for w in vocabulary():
        out.setdefault(len(w), []).append(w)
    return out


def _known(options) -> str | None:
    """Most common known word, also trying with stretched letters squeezed (loooser -> loser).

    Only three or more in a row count, so "l33t" does not become "let"."""
    vocab, options = vocabulary(), list(options)  # a list, because it is read twice
    for form in (lambda w: w, lambda w: re.sub(r"(.)\1{2,}", r"\1", w)):
        found = [form(w) for w in options if len(form(w)) >= 3 and form(w) in vocab]
        if found:
            return max(found, key=vocab.get)
    return None


def _word(token: str) -> str:
    core = token.strip(EDGE)
    # "!" can be a letter (id!ot) or punctuation (lol!), so only inner ones are decoded.
    if not core or core.isalpha() or core.isdigit() or core == "urltoken" or sum(c.isalpha() for c in core) == 0:
        return token
    if "*" in core:
        letters = sum(c.isalpha() for c in core)
        if letters < 3 or letters < len(core) / 2:
            return token
        pattern = re.compile("".join("." if c == "*" else re.escape(c) for c in core))
        hits = {w: vocabulary()[w] for w in _by_length().get(len(core), []) if pattern.fullmatch(w)}
        best = max(hits, key=hits.get, default=None)
        return token.replace(core, best) if best and hits[best] > 0.6 * sum(hits.values()) else token
    joined = re.sub(r"[._\-]", "", core)
    if sum(c.isalpha() for c in joined) < 2:  # 4v5, 30s, 5.5k
        return token
    if joined.isalpha():
        parts = re.split(r"[._\-]+", core)
        # Join "fr.ee", but keep real compounds such as "tower-dive".
        return token.replace(core, joined) if len(joined) >= 3 and joined in vocabulary() and all(parts) and any(len(p) <= 2 for p in parts) else token
    if sum(c in SWAPS for c in joined) > 5 or not all(c.isalpha() or c in SWAPS for c in joined):
        return token
    best = _known("".join(p) for p in itertools.product(*(SWAPS.get(c, c) for c in joined)))
    return token.replace(core, best) if best else token


def _split_words(s: str) -> str | None:
    """Split joined letters into the fewest known words: "noobteam" -> "noob team"."""
    vocab, best = vocabulary(), {0: (0, 0, [])}
    for end in range(1, len(s) + 1):
        options = [(best[i][0] + 1, best[i][1] - vocab[s[i:end]], best[i][2] + [s[i:end]])
                   for i in range(max(0, end - 15), end) if i in best and s[i:end] in vocab]
        if options:
            best[end] = min(options)
    return " ".join(best[len(s)][2]) if len(s) in best else None


def _spaced(m: re.Match) -> str:
    joined = re.sub(r"[ ._\-]", "", m[0])
    plain = "".join(SWAPS.get(c, c)[0] for c in joined)
    if not plain.isalpha() or joined.isdigit():
        return m[0]
    return _split_words(plain) or m[0]


def decode(text: str) -> str:
    """`text` must already be cleaned."""
    text = SPACED.sub(_spaced, text)
    return " ".join(_word(t) for t in text.split())


if __name__ == "__main__":
    print(len(build_vocab()), "words")
