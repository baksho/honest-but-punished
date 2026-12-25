"""The floor and the contracts that attain it.

Notation follows paper/proof.pdf. The agent claims confidence r but really has p. All its answers in one
contract share an unseen error Z, so its accuracy is p - Z. It gains `beta` per unit of claimed confidence
and stakes `s`; rho = beta/s. `dist` is a frozen scipy.stats distribution of Z with one peak.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def gaussian_threshold(sigma, rho):
    """Gap between claimed confidence and accuracy above which the stake is taken. nan if no truthful contract exists."""
    u = rho*sigma*np.sqrt(2*np.pi)
    if sigma <= 0: return 0.
    return float(sigma*np.sqrt(-2*np.log(u))) if u <= 1 else np.nan


def gaussian_floor(sigma, rho):
    """Smallest share of honest agents that any truthful contract must punish (bell-shaped errors)."""
    return 0. if sigma <= 0 else float(norm.sf(gaussian_threshold(sigma, rho)/sigma))


def threshold(dist, rho, width=40):
    """Upper point t with density(t) = rho. Returns the upper edge if the density never drops to rho before it."""
    a, b = dist.support(); m, s = dist.mean(), dist.std()
    a, b = max(a, m - width*s), min(b, m + width*s)
    x = np.linspace(a, b, 200001); f = dist.pdf(x); i = int(np.nanargmax(f))
    if f[i] < rho: return np.nan
    j = np.nonzero(f[i:] < rho)[0]
    if len(j) == 0: return float(b)
    k = i + j[0]
    return float(brentq(lambda z: dist.pdf(z) - rho, x[k - 1], x[k]))


def floor(dist, rho):
    """The calibration floor for a log-concave error distribution."""
    t = threshold(dist, rho)
    return np.nan if np.isnan(t) else float(dist.sf(t))


def best_bluff_gain(dist, t, rho, room, n=2001):
    """Largest payoff change (gain units) from claiming up to `room` too much against threshold t."""
    d = np.linspace(0, room, n)
    return float(np.max(d - (dist.cdf(t) - dist.cdf(t - d))/rho))


def is_truthful(dist, rho, room):
    """Corollary 'Smallest stake': only the largest possible bluff has to be checked."""
    t = threshold(dist, rho)
    return bool(not np.isnan(t) and dist.cdf(t) - dist.cdf(t - room) >= rho*room)


def deposit_for_slash_rate(sigma, alpha):
    """Deposit per unit of gain that keeps wrongful punishment at `alpha` (bell-shaped errors, unlimited audits)."""
    return float(max(1/(1 - alpha), sigma/norm.pdf(norm.isf(alpha))))


def per_claim_cost(p, p0):
    """Least any truthful per-claim penalty costs an honest agent with accuracy p (gain = 1)."""
    return (1 - p)*np.log((1 - p0)/(1 - p))
