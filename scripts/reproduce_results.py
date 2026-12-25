"""Rebuild results/main_results.csv and results/grading_sensitivity.csv from the saved answers in data/answers."""
from pathlib import Path

import pandas as pd

from calibration_floor.estimation import analyse, floor_cost, load

ROOT = Path(__file__).resolve().parents[1]
FIRST = set((ROOT/"data/squad_first_110_articles.txt").read_text(encoding="utf-8").split("\n")) - {""}


def groups(dataset, x):
    """The main test uses only contracts that were not used to form the ideas."""
    new = x[~x.title.isin(FIRST)]
    if dataset == "coqa": return [("main test", x)]
    return [("main test", new), ("all articles", x)] if new.title.nunique() >= 30 else [("exploratory", x)]


def verdict(r):
    s = "survives" if r["sigma_low"] > .027 else "gone" if r["sigma_high"] < .027 else "unclear"
    c = "cheaper" if r["saving_low"] > 0 else "more expensive" if r["saving_high"] < 0 else "not shown"
    return dict(shared_error=s, cost=c)


rows = []
for path in sorted((ROOT/"data/answers").glob("*.jsonl")):
    dataset, model = path.stem.split("_", 1); x = load(path)
    for group, part in groups(dataset, x):
        for cut in (.5, .6, .7, .8, 1.):
            r = analyse(part, group, cut)
            r["floor_cost"] = floor_cost(r["sigma"], r["deposit"])
            rows.append(dict(dataset=dataset, model=model, **r, **verdict(r)))
    print("done", path.name, flush=True)
R = pd.DataFrame(rows).rename(columns=dict(articles="contracts"))
R[R.correct_if_overlap == .6].round(4).to_csv(ROOT/"results/main_results.csv", index=False)
R.round(4).to_csv(ROOT/"results/grading_sensitivity.csv", index=False)
print(R[R.correct_if_overlap == .6][["dataset", "model", "group", "contracts", "sigma", "sigma_low", "sigma_high", "our_cost", "per_claim_cost", "saving", "saving_low", "saving_high", "floor_cost", "shared_error", "cost"]].round(3).to_string(index=False))
