"""Label-delay distributions with a common mean (env MULE_DELAY_DIST: exp [default] | uniform | lognormal | featdep).

featdep: feature-dependent delay. Each mule's mean delay is scaled by w_v = 2 * (1 - r_v) + 1/n, where r_v = rank/n in (0, 1] is
the percentile rank (average rank for ties) of the mule's transaction count (in + out) among the mules of the training window. Busy mules are
discovered quickly, quiet ones slowly; the average scale is 1, so the mean delay is preserved. This is a simulation
assumption (no data on real discovery times), used to test robustness to non-random, feature-dependent labeling.
"""
import os
import numpy as np
from scipy.stats import rankdata

DIST = os.environ.get("MULE_DELAY_DIST", "exp")
LOGN_SIGMA = 1.0       # heavy-tailed: log-normal with sigma 1 (mean preserved)


def activity_weights(activity):
    r = rankdata(activity, method="average") / len(activity)
    return 2.0 * (1.0 - r) + 1.0 / len(activity)


def draw_delay(rng, mean, n, activity=None):
    if mean <= 0:
        return np.zeros(n)
    if DIST == "exp":
        return rng.exponential(mean, n)
    if DIST == "uniform":
        return rng.uniform(0, 2 * mean, n)
    if DIST == "lognormal":
        return rng.lognormal(np.log(mean) - LOGN_SIGMA ** 2 / 2, LOGN_SIGMA, n)
    if DIST == "featdep":
        assert activity is not None and len(activity) == n
        return rng.exponential(mean * activity_weights(activity), n)
    raise ValueError(DIST)
