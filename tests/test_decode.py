import pytest

from moderation.decode import VOCAB_FILE, decode

pytestmark = pytest.mark.skipif(not VOCAB_FILE.exists(), reason="run python -m moderation.decode first")


@pytest.mark.parametrize("raw,expected", [
    ("u are tr4sh", "u are trash"), ("1d10t", "idiot"), ("n o o b t e a m", "noob team"),
    ("l.o.s.e.r", "loser"), ("st*pid", "stupid"), ("what a l000ser", "what a loser"), ("fr.ee sk.ins", "free skins"),
])
def test_disguises_are_undone(raw, expected):
    assert decode(raw) == expected


@pytest.mark.parametrize("text", ["gr8 game m8", "rip 4v5", "1v1 me", "30s pause?", "t_t", "5.5k mmr", "lol!",
                                  "xx_sn1per_xx", "go to urltoken", "wait 10 min", "a b", "", "score is 15-6", "l33t skills", "4vs5"])
def test_normal_chat_is_untouched(text):
    assert decode(text) == text
