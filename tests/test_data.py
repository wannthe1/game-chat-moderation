import pytest

from moderation.build_data import ROOT, build
from moderation.scam_data import generate
from moderation.text import clean


@pytest.mark.parametrize("raw,expected", [
    ("GG [SEPA] EZ", "gg ez"),
    ("ｆｒｅｅ ro\u200bbux", "free robux"),
    ("go to https://a.example/x?y=1 now", "go to urltoken now"),
    ("noooooooob", "nooob"),
    ("gg.ez mid", "gg.ez mid"),
    ("   ", ""),
])
def test_clean(raw, expected):
    assert clean(raw) == expected


def test_scam_templates_do_not_cross_splits():
    seen = {}
    for row in generate(per_template=3):
        assert seen.setdefault(row["group"], row["split"]) == row["split"]


def test_generation_is_repeatable():
    assert generate(3) == generate(3)


@pytest.fixture(scope="module")
def data():
    if not (ROOT / "data/raw/conda/CONDA_train.csv").exists():
        pytest.skip("CONDA not downloaded")
    return build()


def test_no_group_crosses_splits(data):
    assert data.groupby("group")["split"].nunique().max() == 1


def test_no_player_names_kept(data):
    assert set(data.columns) == {"text", "toxic", "scam", "split", "source", "group", "seen_in_train"}


def test_every_split_has_both_labels(data):
    assert (data.groupby("split")[["toxic", "scam"]].sum() > 0).all().all()
