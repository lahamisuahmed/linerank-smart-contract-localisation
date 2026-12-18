"""Localisation measures (per contract, given that the contract contains the class), as used in line-level
vulnerability localisation (LineVul, LineVD): Top-k accuracy, reciprocal rank of the first vulnerable line, initial
false alarms (IFA), and pooled Effort@20%Recall."""
import numpy as np
from math import comb

KS = (1, 3, 5, 10)


def per_contract(scores, y, rng=None):
    """scores, y: arrays over the candidate lines of one contract. Ties are broken at random (rng) so that equal scores
    earn the expected, not the best, rank."""
    rng = rng or np.random.default_rng(0)
    order = np.lexsort((rng.random(len(scores)), -scores))
    ranked = y[order]
    first = int(np.argmax(ranked)) + 1
    out = {f"top{k}": float(ranked[:k].any()) for k in KS}
    out.update(rr=1.0 / first, ifa=float(first - 1), recall5=float(ranked[:5].sum() / max(y.sum(), 1)))
    return out


def random_expectation(n, m):
    """Expected measures of a uniformly random ranking of n lines with m vulnerable ones (exact)."""
    out = {f"top{k}": 1 - comb(n - m, min(k, n)) / comb(n, min(k, n)) if n - m >= min(k, n) else 1.0 for k in KS}
    # P(first positive at position r) = C(n-r, m-1)/C(n, m)
    r = np.arange(1, n - m + 2)
    pr = np.array([comb(n - x, m - 1) for x in r], dtype=float) / comb(n, m)
    out.update(rr=float((pr / r).sum()), ifa=float(((r - 1) * pr).sum()), recall5=min(5, n) / n)
    return out


def effort_at_recall(scores, y, target=0.2):
    """Fraction of all candidate lines (pooled over contracts) to inspect, in score order, to find `target` of the
    vulnerable lines."""
    order = np.argsort(-scores, kind="stable")
    c = np.cumsum(y[order])
    need = int(np.ceil(target * y.sum()))
    return float((np.searchsorted(c, need) + 1) / len(y)) if need > 0 else np.nan
