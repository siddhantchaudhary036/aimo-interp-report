"""Exact mechanics of accuracy-drop robustness labels. **Agent: Siddhant's agent** (2026-11-03).

A case (model, problem) is sampled n0 times on the original problem and n_f times on each perturbation family f.
max_drop = max_f (acc_0 - acc_f). Label: robust if max_drop <= lo, spurious if max_drop >= hi, else unlabeled.

Everything here is exact (sums over binomial / hypergeometric lattices), no Monte Carlo, numpy only.

Main entry points
- label_probs(p, deltas, n0, nf, lo, hi)          P(robust), P(spurious), P(unlabeled) for true accuracy p and
                                                   true per-family drops deltas.
- conditional_null(counts, n0, nf, lo, hi)         Under H0 (all conditions share one accuracy), conditional on the
                                                   case's total number of correct samples the split across
                                                   conditions is multivariate hypergeometric, so P(label | total, H0)
                                                   needs no estimate of p. Returns P(spurious | T, H0), P(robust |
                                                   T, H0) and the exact p-value of the observed max_drop.
- eb_fit(rows, ...)                                Empirical-Bayes mixture: per-family drop prior G (NPMLE on a grid)
                                                   and uniform p; posterior P(true robust / true spurious) per row.
- split_half(...)                                  Hypergeometric split-half label agreement from counts only.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np

EPS = 1e-9


# ----------------------------------------------------------------------------- basic pmfs

@lru_cache(maxsize=None)
def _logfact(n: int) -> float:
    return math.lgamma(n + 1)


def binom_pmf(n: int, p: float) -> np.ndarray:
    from scipy.stats import binom
    p = min(max(float(p), 0.0), 1.0)
    return binom.pmf(np.arange(n + 1), n, p)


def _drop_le(c0: int, n0: int, nf: int, t: float) -> np.ndarray:
    """Boolean over cf = 0..nf: c0/n0 - cf/nf <= t (with float tolerance)."""
    cf = np.arange(nf + 1)
    return (c0 / n0 - cf / nf) <= t + EPS


def _drop_ge(c0: int, n0: int, nf: int, t: float) -> np.ndarray:
    cf = np.arange(nf + 1)
    return (c0 / n0 - cf / nf) >= t - EPS


# ----------------------------------------------------------------------------- forward model

def label_probs(p: float, deltas: Sequence[float], n0: int, nf: Sequence[int] | int,
                lo: float = 0.10, hi: float = 0.25, base_min: int = 0) -> dict:
    """Exact label distribution for one case.

    p: true accuracy on the original. deltas: true drop per family (variant accuracy = p - delta, clipped to [0, 1]).
    n0: samples on the original; nf: samples per family (int or one per family).
    base_min: cases with fewer than base_min correct originals are dropped (an optional base filter); the returned
    probabilities are then conditional on passing the filter, and 'p_pass' gives the pass probability.
    """
    from scipy.stats import binom
    F = len(deltas)
    nfs = [int(nf)] * F if np.isscalar(nf) else [int(x) for x in nf]
    c0 = np.arange(n0 + 1)
    b0 = binom.pmf(c0, n0, min(max(p, 0.0), 1.0))
    b0 = np.where(c0 >= base_min, b0, 0.0)
    pass_ = float(b0.sum())
    all_le_lo = np.ones(n0 + 1)
    all_lt_hi = np.ones(n0 + 1)
    for f in range(F):
        q = min(max(p - deltas[f], 0.0), 1.0)
        n = nfs[f]
        # drop <= lo  <=>  cf >= n (c0/n0 - lo)       ;  drop < hi  <=>  cf > n (c0/n0 - hi)
        kmin_lo = np.ceil(n * (c0 / n0 - lo) - 1e-7)          # smallest cf with drop <= lo
        kmin_hi = np.floor(n * (c0 / n0 - hi) + 1e-7) + 1     # smallest cf with drop < hi
        all_le_lo *= binom.sf(kmin_lo - 1, n, q)
        all_lt_hi *= binom.sf(kmin_hi - 1, n, q)
    pr = float((b0 * all_le_lo).sum())
    ps = float((b0 * (1.0 - all_lt_hi)).sum())
    if pass_ <= 0:
        return {"robust": float("nan"), "spurious": float("nan"), "unlabeled": float("nan"), "p_pass": 0.0}
    return {"robust": pr / pass_, "spurious": ps / pass_, "unlabeled": 1.0 - (pr + ps) / pass_, "p_pass": pass_}


def true_label(deltas: Sequence[float], lo: float = 0.10, hi: float = 0.25) -> str:
    m = max(deltas)
    return "robust" if m <= lo + EPS else ("spurious" if m >= hi - EPS else "unlabeled")


# ----------------------------------------------------------------------------- conditional null (exact, p-free)

def _mvhyper_logp(counts: Sequence[int], sizes: Sequence[int]) -> float:
    T, N = sum(counts), sum(sizes)
    lp = -(_logfact(N) - _logfact(T) - _logfact(N - T))
    for c, n in zip(counts, sizes):
        lp += _logfact(n) - _logfact(c) - _logfact(n - c)
    return lp


def _enumerate_splits(T: int, sizes: Sequence[int]):
    """All (c0, c1, ..., cF) with sum T and 0 <= ci <= sizes[i]."""
    if len(sizes) == 1:
        if 0 <= T <= sizes[0]:
            yield (T,)
        return
    for c in range(max(0, T - sum(sizes[1:])), min(T, sizes[0]) + 1):
        for rest in _enumerate_splits(T - c, sizes[1:]):
            yield (c,) + rest


def conditional_null(counts: Sequence[int], n0: int, nf: Sequence[int], lo: float = 0.10,
                     hi: float = 0.25) -> dict:
    """counts = (c0, c_1..c_F). Under H0 the allocation of the T = sum(counts) correct samples over conditions is
    multivariate hypergeometric. Returns P(spurious|T,H0), P(robust|T,H0) and the one-sided exact p-value
    P(max_drop >= observed | T, H0)."""
    sizes = [int(n0)] + [int(x) for x in nf]
    T = int(sum(counts))
    obs = max(counts[0] / n0 - counts[f + 1] / sizes[f + 1] for f in range(len(nf)))
    ps = pr = pval = 0.0
    for split in _enumerate_splits(T, sizes):
        w = math.exp(_mvhyper_logp(split, sizes))
        md = max(split[0] / n0 - split[f + 1] / sizes[f + 1] for f in range(len(nf)))
        if md >= hi - EPS:
            ps += w
        elif md <= lo + EPS:
            pr += w
        if md >= obs - EPS:
            pval += w
    return {"T": T, "N": sum(sizes), "p_spurious_null": ps, "p_robust_null": pr, "pvalue": pval,
            "max_drop": obs}


def poisson_binomial(ps: Sequence[float]) -> np.ndarray:
    """Distribution of the number of successes of independent Bernoulli(ps)."""
    d = np.array([1.0])
    for p in ps:
        d = np.convolve(d, [1.0 - p, p])
    return d


def storey_pi0(pvals: Sequence[float], lam: float = 0.5) -> float:
    """Storey's estimate of the share of true nulls among tested hypotheses (conservative for discrete p)."""
    pv = np.asarray(pvals, float)
    return float(min(1.0, (pv > lam).mean() / (1.0 - lam))) if len(pv) else float("nan")


# ----------------------------------------------------------------------------- empirical-Bayes mixture

P_GRID = np.linspace(0.0, 1.0, 41)
D_GRID = np.round(np.arange(-0.40, 1.0001, 0.05), 4)


def _bin_lik(n: int, c: int, q: np.ndarray) -> np.ndarray:
    """Binomial likelihood of c successes in n at probabilities q (0 outside [0, 1])."""
    from scipy.stats import binom
    valid = (q >= -1e-9) & (q <= 1 + 1e-9)
    out = np.zeros_like(q, dtype=float)
    out[valid] = binom.pmf(c, n, np.clip(q[valid], 0.0, 1.0))
    return out


def eb_fit(rows: Sequence[Sequence[int]], n0: int, nf: Sequence[int], iters: int = 300,
           lo: float = 0.10, hi: float = 0.25) -> dict:
    """NPMLE of the per-family drop prior G on D_GRID (shared by families, independent across them given p),
    uniform prior on p. Families factorise given p, so everything is O(P x F x D) per row.
    Returns G and per-row posteriors P(true robust) = P(max_f d_f <= lo), P(true spurious) = P(max_f d_f >= hi)."""
    F = len(nf)
    Q = P_GRID[:, None] - D_GRID[None, :]
    L0 = [_bin_lik(n0, int(r[0]), P_GRID) for r in rows]                         # [P]
    Lf = [[_bin_lik(int(nf[f]), int(r[f + 1]), Q) for f in range(F)] for r in rows]  # F x [P, D]
    G = np.full(len(D_GRID), 1.0 / len(D_GRID))
    for _ in range(iters):
        acc = np.zeros(len(D_GRID))
        for l0, lfs in zip(L0, Lf):
            M = np.stack([lf @ G for lf in lfs])            # [F, P]
            joint = l0 * np.prod(M, axis=0)                 # [P]
            tot = joint.sum()
            if tot <= 0:
                continue
            for f in range(F):
                others = joint / np.where(M[f] > 0, M[f], np.inf)   # l0 * prod_{g != f} M_g
                acc += (others[:, None] * lfs[f] * G[None, :]).sum(0) / tot
        G = acc / acc.sum()
    lo_mask, hi_mask = D_GRID <= lo + EPS, D_GRID >= hi - EPS
    post = []
    for l0, lfs in zip(L0, Lf):
        M = np.stack([lf @ G for lf in lfs])
        wp = l0 * np.prod(M, axis=0)
        wp = wp / wp.sum()
        all_lo = np.prod(np.stack([(lf[:, lo_mask] @ G[lo_mask]) / np.where(m > 0, m, np.inf)
                                   for lf, m in zip(lfs, M)]), axis=0)
        none_hi = np.prod(np.stack([(lf[:, ~hi_mask] @ G[~hi_mask]) / np.where(m > 0, m, np.inf)
                                    for lf, m in zip(lfs, M)]), axis=0)
        post.append({"p_true_robust": float((wp * all_lo).sum()),
                     "p_true_spurious": float((wp * (1.0 - none_hi)).sum()),
                     "mean_p": float((wp * P_GRID).sum())})
    return {"G": G, "grid": D_GRID, "posterior": post}


# ----------------------------------------------------------------------------- split-half reliability

def _hyper_draw(rng, n: int, c: int, m: int) -> int:
    """Number of correct among m drawn without replacement from n samples of which c are correct."""
    return int(rng.hypergeometric(c, n - c, m)) if 0 < m < n else (c if m == n else 0)


def label_of(c0: int, n0: int, cfs: Sequence[int], nfs: Sequence[int], lo: float = 0.10, hi: float = 0.25) -> str:
    md = max(c0 / n0 - cf / nf for cf, nf in zip(cfs, nfs))
    return "robust" if md <= lo + EPS else ("spurious" if md >= hi - EPS else "unlabeled")


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def split_half(rows: Sequence[Sequence[int]], n0: int, nf: Sequence[int], n_splits: int = 2000, seed: int = 1234,
               lo: float = 0.10, hi: float = 0.25) -> dict:
    """Split every condition's samples in two halves (without replacement, from counts), relabel each half with the
    same thresholds, and measure agreement. Halves have half the samples, so this is a lower bound on full-size
    test-retest agreement."""
    rng = np.random.default_rng(seed)
    h0 = n0 // 2
    hf = [n // 2 for n in nf]
    kap3, kap2, agree_lab, flip = [], [], [], []
    for _ in range(n_splits):
        la, lb = [], []
        for r in rows:
            a0 = _hyper_draw(rng, n0, r[0], h0)
            af = [_hyper_draw(rng, nf[f], r[f + 1], hf[f]) for f in range(len(nf))]
            la.append(label_of(a0, h0, af, hf, lo, hi))
            lb.append(label_of(r[0] - a0, n0 - h0, [r[f + 1] - af[f] for f in range(len(nf))],
                               [nf[f] - hf[f] for f in range(len(nf))], lo, hi))
        la, lb = np.asarray(la), np.asarray(lb)
        kap3.append(cohen_kappa(la, lb))
        both = (la != "unlabeled") & (lb != "unlabeled")
        if both.sum() > 1 and len(set(la[both]) | set(lb[both])) > 1:
            kap2.append(cohen_kappa(la[both], lb[both]))
            agree_lab.append(float((la[both] == lb[both]).mean()))
        sp = (la == "spurious")
        if sp.any():
            flip.append(float((lb[sp] != "spurious").mean()))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]  # noqa: E731
    return {"kappa_3class": round(float(np.nanmean(kap3)), 3), "kappa_3class_ci": q(kap3),
            "kappa_labelled": round(float(np.nanmean(kap2)), 3) if kap2 else None,
            "kappa_labelled_ci": q(kap2) if kap2 else None,
            "agree_labelled": round(float(np.mean(agree_lab)), 3) if agree_lab else None,
            "spurious_not_replicated": round(float(np.mean(flip)), 3) if flip else None,
            "half_sizes": [h0] + hf}


# ----------------------------------------------------------------------------- recipe calculator

def recipe_error(n0: int, nf: int, F: int, lo: float = 0.10, hi: float = 0.25, p_grid=None, fragile_delta=0.30,
                 base_min: int = 0) -> dict:
    """For a recipe (n0 originals, nf per family, F families): worst-case and mean (over p in p_grid) probability that
    a truly robust case (all deltas 0) is labelled spurious, and that a truly fragile case (one family drops by
    fragile_delta) is labelled robust."""
    p_grid = np.linspace(0.2, 0.95, 16) if p_grid is None else np.asarray(p_grid)
    fs, fr = [], []
    for p in p_grid:
        a = label_probs(p, [0.0] * F, n0, nf, lo, hi, base_min)
        fs.append(a["spurious"])
        if p >= fragile_delta + 0.05:   # a drop of fragile_delta is only possible when p > fragile_delta
            b = label_probs(p, [fragile_delta] + [0.0] * (F - 1), n0, nf, lo, hi, base_min)
            fr.append(b["robust"])
    return {"n0": n0, "nf": nf, "F": F, "samples": n0 + nf * F,
            "false_spurious_max": float(np.nanmax(fs)), "false_spurious_mean": float(np.nanmean(fs)),
            "missed_fragile_max": float(np.nanmax(fr)), "missed_fragile_mean": float(np.nanmean(fr))}


def cheapest_recipe(target: float = 0.05, F: int = 2, lo: float = 0.10, hi: float = 0.25, fragile_delta: float = 0.30,
                    n_max: int = 200, step: int = 2) -> dict | None:
    """Smallest total sample count (n0 = nf searched on a grid, plus n0 = 2 nf) with both worst-case error rates
    <= target over p in [0.2, 0.95]."""
    best = None
    for n in range(step, n_max + 1, step):
        for n0 in (n, 2 * n):
            r = recipe_error(n0, n, F, lo, hi, fragile_delta=fragile_delta)
            if r["false_spurious_max"] <= target and r["missed_fragile_max"] <= target:
                if best is None or r["samples"] < best["samples"]:
                    best = r
        if best is not None and n * (F + 1) > best["samples"]:
            break
    return best
