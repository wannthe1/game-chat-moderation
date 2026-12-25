import random

import numpy as np
import pandas as pd
import pytest

from moderation import calibration
from moderation.build_data import ROOT
from moderation.robust_data import disguise, identity_templates, load_civil, robust_train
from moderation.text import clean

HAS_CIVIL = (ROOT / "data/raw/civil/test.parquet").exists()
needs_civil = pytest.mark.skipif(not HAS_CIVIL, reason="Civil Comments not downloaded")


def test_disguise_changes_text_and_is_repeatable():
    assert disguise("trash team", random.Random(1)) == disguise("trash team", random.Random(1))
    assert sum(disguise("you are a loser", random.Random(i)) != "you are a loser" for i in range(50)) > 40


def test_calibration_fixes_overconfident_scores():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.02, 0.98, 20000)
    y = rng.random(20000) < true_p
    logit = np.log(true_p / (1 - true_p))
    bad = 1 / (1 + np.exp(-(3 * logit + 1)))
    fixed = calibration.apply(bad, calibration.fit(y, bad))
    assert calibration.error(y, bad) > 0.05 > 0.02 > calibration.error(y, fixed)
    assert (np.argsort(bad) == np.argsort(fixed)).all()


@needs_civil
def test_no_test_text_in_robust_training():
    df = pd.read_csv(ROOT / "data/processed/messages.csv", keep_default_na=False)
    civil = load_civil()
    held_out = set(civil.loc[civil["split"] != "train", "text"])
    for f in ("challenge.csv", "challenge_v2.csv", "challenge_v3_disguise.csv"):
        held_out |= set(pd.read_csv(ROOT / "data/handwritten" / f)["text"].map(clean))
    added = robust_train(df[df["split"] == "train"]).query("source != 'conda' and source != 'synthetic'")
    assert not set(added["text"]) & held_out


def test_templates_have_both_labels():
    assert {r["toxic"] for r in identity_templates()} == {0, 1}
