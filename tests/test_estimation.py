from pathlib import Path

import numpy as np

from calibration_floor.estimation import analyse, load, sigma

ROOT = Path(__file__).resolve().parents[1]


def test_sigma_recovers_a_known_value():
    rng = np.random.default_rng(0); est = []
    for _ in range(10):
        s = np.repeat(np.arange(300), 28); c = rng.choice([.55, .7, .85], len(s))
        y = (rng.random(len(s)) < np.clip(c - rng.normal(0, .08, 300)[s], 0, 1)).astype(float)
        est.append(sigma(c, y, s, nb=2)[0])
    assert abs(np.mean(est) - .08) < .006


def test_reported_coqa_result():
    x = load(ROOT/"data/answers/coqa_Qwen2.5-7B_8bit.jsonl"); r = analyse(x, "all", .6)
    assert len(x) == 10000 and x.title.nunique() == 500
    assert abs(r["sigma"] - .0376) < 5e-4 and r["punished"] == 18
    assert abs(r["saving"] - .0694) < 5e-4


def test_no_official_answers_in_the_published_data():
    for f in (ROOT/"data/answers").glob("*.jsonl"): assert "gold" not in load(f).columns
