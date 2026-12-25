"""Contracts whose threshold is learned from past honest contracts (paper, section 7).

One part of the past data picks a threshold; the rest certifies that no bluff gains more than ETA.
If that fails, use the per-claim contract. Assumes the upper tail of the honest gap is log-concave.
"""
import numpy as np
from scipy.special import betaincinv, ndtr

ETA = .01      # largest allowed gain from bluffing
TEMPLATES = np.array([(.5, 1.2, 2.4), (.8, 1.6, 2.6), (.35, .9, 1.9), (1., 2., 3.), (.6, 1.5, 3.)])   # widths, in SDs
GRID = 80


def lower(k, n, d):
    """Exact (Clopper-Pearson) lower bound on a probability."""
    return np.where(k > 0, betaincinv(np.maximum(k, 1e-9), n - k + 1., d), 0.)


def upper(k, n, d):
    return np.where(k < n, betaincinv(k + 1., np.maximum(n - k, 1e-9), 1 - d), 1.)


def bluff_gain_bound(a, A, W, room, s):
    """Theorem 'Certificate'. a <= P(gap > t), A[..., j] <= P(t - W_j < gap <= t). Evaluated on a grid of bluffs."""
    A = np.maximum.accumulate(A, -1); X = np.concatenate([np.zeros_like(W[..., :1]), W], -1)
    Y = np.log(np.maximum(a, 1e-300)[..., None] + np.concatenate([np.zeros_like(A[..., :1]), A], -1))
    G = np.full(a.shape, -1.)
    for x in np.linspace(0, room, GRID):
        l = np.full(a.shape, -np.inf)
        for j in range(X.shape[-1] - 1):
            th = (x - X[..., j])/(X[..., j + 1] - X[..., j]); inside = (th >= 0) & (th <= 1)
            l = np.where(inside, np.maximum(l, (1 - th)*Y[..., j] + th*Y[..., j + 1]), l)
        l = np.where(x >= X[..., -1], Y[..., -1], l)
        G = np.maximum(G, x - s*np.maximum(np.exp(l) - a, 0))
    return G


def plan(n, room, s, delta, slack=.8):
    """For each possible spread, the highest threshold expected to pass certification with n contracts."""
    spread = np.linspace(.03, .25, 45); z = np.arange(2.6, .2, -.04)
    sg, zz, ti = np.meshgrid(spread, z, np.arange(len(TEMPLATES)), indexing="ij"); q = delta/5; T = TEMPLATES[ti]
    pa = ndtr(-zz); pA = ndtr(-(zz[..., None] - T)) - pa[..., None]
    pad = lambda p: np.maximum(n*p - slack*np.sqrt(n*p*(1 - p)), 0)
    G = bluff_gain_bound(lower(pad(pa), n, q), lower(pad(pA), n, q), T*sg[..., None], room, s); ok = G <= ETA
    some = ok.any(2); iz = some.argmax(1); r = np.arange(len(spread))
    return spread, some.any(1), z[iz], TEMPLATES[np.where(ok[r, iz], -G[r, iz], -9).argmax(1)]


_plans = {}


def learn(gaps, room, s, delta=.05):
    """gaps: (repeats, past contracts) array of honest gaps (claimed confidence minus audited accuracy).
    Returns for each row: certified?, threshold, upper bound on the honest punishment rate."""
    gaps = np.atleast_2d(gaps); N = gaps.shape[1]; n1 = int(N/3); n = N - n1; key = (n, round(room, 4), s, delta)
    if key not in _plans: _plans[key] = plan(n, room, s, delta)
    spread, has, z, T = _plans[key]
    m, sd = gaps[:, :n1].mean(1), gaps[:, :n1].std(1, ddof=1); i = np.clip(np.searchsorted(spread, sd), 0, len(spread) - 1)
    t = m + z[i]*sd; W = T[i]*sd[:, None]; C = gaps[:, n1:]; q = delta/5
    ka = (C > t[:, None]).sum(1); kA = np.stack([((C > (t - W[:, j])[:, None]) & (C <= t[:, None])).sum(1) for j in range(3)], 1)
    ok = has[i] & (bluff_gain_bound(lower(ka, n, q), lower(kA, n, q), W, room, s) <= ETA)
    return ok, t, upper(ka, n, q)
