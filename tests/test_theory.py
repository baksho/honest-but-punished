import numpy as np
from scipy import stats

from calibration_floor.certificate import ETA, learn
from calibration_floor.theory import (best_bluff_gain, deposit_for_slash_rate, floor, gaussian_floor,
                                      is_truthful, per_claim_cost, threshold)


def test_bell_shaped_floor_matches_general_formula():
    for sigma, rho in ((.05, 1.), (.08, .5), (.115, .3)):
        assert abs(floor(stats.norm(0, sigma), rho) - gaussian_floor(sigma, rho)) < 1e-6


def test_floor_value_in_the_paper():          # Gaussian, SD 0.08, rho 0.5: .0160
    assert abs(gaussian_floor(.08, .5) - .0160) < 5e-4


def test_no_shared_error_means_no_floor():
    assert gaussian_floor(0, 1.) == 0
    assert floor(stats.uniform(-.1, .2), 1.) == 0      # density never falls to rho before the edge


def test_too_small_a_deposit_has_no_truthful_contract():
    assert np.isnan(gaussian_floor(.5, 2.))


def test_only_the_largest_bluff_needs_checking():
    rng = np.random.default_rng(0)
    for _ in range(200):
        H = [stats.norm(0, .1), stats.laplace(0, .07), stats.logistic(0, .055)][rng.integers(3)]
        rho, room = rng.uniform(.3, 2.5), rng.uniform(.03, .6); t = threshold(H, rho)
        if np.isnan(t) or abs((H.cdf(t) - H.cdf(t - room))/rho - room) < 1e-6: continue
        assert is_truthful(H, rho, room) == (best_bluff_gain(H, t, rho, room) <= 1e-9)


def test_deposit_thresholds():                # 0.027 at 1% and 0.109 at 5%
    assert deposit_for_slash_rate(.026, .01) == 1/.99
    assert deposit_for_slash_rate(.028, .01) > 1/.99
    assert deposit_for_slash_rate(.108, .05) == 1/.95
    assert deposit_for_slash_rate(.110, .05) > 1/.95


def test_per_claim_cost_is_zero_at_the_lowest_type():
    assert per_claim_cost(.4, .4) == 0 and per_claim_cost(.7, .4) > 0


def test_certificate_rarely_wrong():
    rng = np.random.default_rng(0); H = stats.norm(0, .1); room = .25
    ok, t, up = learn(H.rvs((400, 430), random_state=rng), room, 1.)
    d = np.linspace(0, room, 100); gain = (d - (H.cdf(t)[:, None] - H.cdf(t[:, None] - d))).max(1)
    assert ok.mean() > .5
    assert (ok & ((gain > ETA + 1e-6) | (H.sf(t) > up))).mean() <= .05
