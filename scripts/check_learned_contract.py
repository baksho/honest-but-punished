"""Simulate the learned contract for eight error shapes. Writes results/learned_contract_check.csv.
Families marked * break the assumption (their tails are not log-concave)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

from calibration_floor.certificate import ETA, learn

SD, ROOM, PER_CLAIM, REPEATS = .10, .25, .10, 3000
x = np.linspace(-1.5, 1.5, 60001); g = SD*6**.5/np.pi
CDF = {"Gaussian": stats.norm(0, SD).cdf(x), "Laplace": stats.laplace(0, SD/2**.5).cdf(x), "Logistic": stats.logistic(0, SD*3**.5/np.pi).cdf(x),
       "Skew right": stats.gumbel_r(-.5772*g, g).cdf(x), "Skew left": stats.gumbel_l(.5772*g, g).cdf(x), "Uniform": stats.uniform(-SD*3**.5, 2*SD*3**.5).cdf(x),
       "Student t3*": stats.t(3, 0, SD/3**.5).cdf(x), "Mixture*": .9*ndtr(x/.07) + .1*ndtr(x/.235)}
rng = np.random.default_rng(1); d = np.linspace(0, ROOM, 120); rows = []
for s in (.75, 1., 1.5):
    for name, c in CDF.items():
        F = lambda v: np.interp(v, x, c, left=0, right=1)
        for N in (40, 60, 110, 200, 430, 1000):
            ok, t, a_up = learn(np.interp(rng.random((REPEATS, N)), c, x), ROOM, s); a = 1 - F(t)
            gain = (d[None] - s*(F(t)[:, None] - F(t[:, None] - d[None]))).max(1)
            rows.append(dict(deposit=s, errors=name, N=N, certified=ok.mean(), certified_but_gain_over_1pt=(ok & (gain > ETA + 1e-6)).mean(),
                             worst_gain_if_certified=gain[ok].max() if ok.any() else np.nan, slash_above_bound=(ok & (a > a_up)).mean(),
                             cost_when_certified=(s*a[ok]).mean() if ok.any() else np.nan, avg_cost_with_fallback=np.where(ok, s*a, PER_CLAIM).mean()))
W = pd.DataFrame(rows).round(4); W.to_csv(Path(__file__).resolve().parents[1]/"results/learned_contract_check.csv", index=False)
print(W[W.deposit == 1].pivot(index="errors", columns="N", values="avg_cost_with_fallback").to_string())
print("largest share of runs with a false certificate:", W.certified_but_gain_over_1pt.max())
