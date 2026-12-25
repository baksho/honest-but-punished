"""Measure the shared error in real model answers, and compare the two contracts on them.

Input is a table with one row per answer: `title` (the contract it belongs to), `f1` (word overlap with
the official answer) and `lp` (log-probability the model gave its own answer).
Everything used to judge one contract is fitted on the *other* contracts.
These functions are the same as in notebooks/run_documents.ipynb; tests/test_notebook_sync.py checks that.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

from .theory import gaussian_floor


def recal(x, y, s):
    """Correct confidence using all the other articles."""
    x = (x - x.mean())/(x.std() + 1e-9); X = np.c_[np.ones_like(x), x]; out = np.empty(len(x))
    for b in np.unique(s):
        k = s == b; Z, t, w = X[~k], y[~k], np.zeros(2)
        for _ in range(60):
            p = 1/(1 + np.exp(-Z@w)); step = np.linalg.solve((Z*(p*(1-p))[:, None]).T@Z + 1e-3*np.eye(2), Z.T@(t - p) - 1e-3*w); w = w + step
            if abs(step).max() < 1e-9: break
        out[k] = 1/(1 + np.exp(-X[k]@w))
    return out


def sigma(c, y, s, slope=False, nb=4000):
    """Spread of article-level error after removing question-sampling noise, with a 95% bootstrap range over articles."""
    G = pd.DataFrame(dict(c=c, y=y, s=s)).groupby("s"); n = G.size().values; ok = n >= 2
    P, M, vy, vc = G.c.mean().values, G.y.mean().values, G.y.var().values, G.c.var().values
    cov = np.array([np.cov(g.c, g.y)[0, 1] if len(g) > 1 else 0. for _, g in G]); P, M, vy, vc, cov, n = [a[ok] for a in (P, M, vy, vc, cov, n)]
    def est(i):
        b = np.polyfit(P[i], M[i], 1)[0] if slope else 1.
        if b < .1: return np.nan
        v = (M[i] - b*P[i]).var(ddof=2 if slope else 1) - ((vy + b*b*vc - 2*b*cov)/n)[i].mean()
        return np.sqrt(max(v, 0))/b
    r = np.random.default_rng(0); B = [est(i) for i in r.integers(0, len(n), (nb, len(n)))]
    return est(np.arange(len(n))), *np.nanquantile(B, [.025, .975])


def contracts(x, seed=1, nb=10000):
    """Our contract and the best per-claim penalty on the same answers, at the same deposit."""
    g = x.groupby("title", sort=False); t = pd.DataFrame(dict(p=g.c.mean(), m=g.ok.mean(), n=g.size(), vy=g.ok.var(), vc=g.c.var()))
    t["cv"] = [np.cov(k.c, k.ok)[0, 1] for _, k in g]; t["w"] = [(k.c*(1 - k.c)).mean()/len(k) for _, k in g]; fit = []
    for i in range(len(t)):
        o = t.drop(t.index[i]); lam, a = np.polyfit(o.p, o.m, 1); e = a + lam*o.p - o.m
        fit.append((a, lam, max(e.var(ddof=2) - ((o.vy + lam**2*o.vc - 2*lam*o.cv)/o.n).mean(), 1e-6)))
    a, lam, v = np.array(fit).T; p0 = t.p.min(); pen = np.log((1 - p0)/(1 - t.p.values)); s = pen.max()
    per = pen*(1 - t.m.values); sd = np.sqrt(v + t.w.values)
    thr = sd*np.sqrt(np.maximum(-2*np.log(np.minimum(sd*np.sqrt(2*np.pi)/(s*lam), 1)), 0))
    hit = (a + lam*t.p.values - t.m.values) > thr; d = per - s*hit
    B = d[np.random.default_rng(seed).integers(0, len(d), (nb, len(d)))].mean(1); lo, hi = np.quantile(B, [.025, .975])
    return dict(deposit=s, punished=int(hit.sum()), punished_expected=stats.norm.sf(thr/sd).sum(), our_cost=s*hit.mean(), per_claim_cost=per.mean(), saving=d.mean(), saving_low=lo, saving_high=hi)


def auc(c, y): return (rankdata(c)[y == 1].sum() - y.sum()*(y.sum() + 1)/2)/(y.sum()*(len(y) - y.sum()))


def analyse(x, group, cut):
    x = x.copy(); x["ok"] = (x.f1 >= cut).astype(float); pr = np.clip(np.exp(x.lp.values), 1e-4, 1 - 1e-4)
    x["c"] = recal(np.log(pr/(1 - pr)), x.ok.values, x.title.values)
    q = sigma(x.c.values, x.ok.values, x.title.values, slope=True)
    return dict(group=group, correct_if_overlap=cut, articles=x.title.nunique(), answers=len(x), accuracy=x.ok.mean(), internal_auc=auc(pr, x.ok.values),
                sigma=q[0], sigma_low=q[1], sigma_high=q[2], **contracts(x))


def floor_cost(sigma_value, deposit):
    """Cost to honest agents that remains with unlimited questions (bell-shaped errors, gain = 1)."""
    return deposit*gaussian_floor(sigma_value, 1/deposit)


def load(path):
    """Read an answers file, skipping a half-written last line."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try: rows.append(json.loads(line))
            except ValueError: pass
    return pd.DataFrame(rows).drop_duplicates("id").reset_index(drop=True)
