"""Seeded bit-error models. Every function returns the sorted array of DISTINCT bit positions to flip.

single(rng, n)                 one uniformly random bit
k_flips(rng, n, k)             k distinct uniformly random bits (independent single-bit errors, spatially separated in general)
burst(rng, n, L, style)        one burst of length L (first and last bit of the burst in error)
                               style 'standard': first & last bit flipped, each interior bit flipped with probability 1/2
                               style 'paper'   : the model of the submitted manuscript - first bit flipped, each of the next
                                                 L-1 bits flipped with probability 1/2 (so the effective length is <= L)
multi_burst(rng, n, k, L)      k non-overlapping bursts of length L at random positions
"""
import numpy as np


def single(rng, n):
    return np.array([int(rng.integers(0, n))])


def k_flips(rng, n, k):
    return np.sort(rng.choice(n, size=k, replace=False)).astype(np.int64)


def burst(rng, n, L, style='standard', start=None):
    p = int(rng.integers(0, n - L + 1)) if start is None else start
    if style == 'standard':
        if L == 1:
            return np.array([p])
        flips = [p, p + L - 1] + [p + i for i in range(1, L - 1) if rng.random() < 0.5]
    elif style == 'paper':
        flips = [p] + [p + i for i in range(1, L) if rng.random() < 0.5]
    else:
        raise ValueError(style)
    return np.array(sorted(set(flips)), dtype=np.int64)


def multi_burst(rng, n, k, L, style='standard'):
    """k bursts with non-overlapping windows (rejection sampling on the start positions)."""
    starts = []
    while len(starts) < k:
        p = int(rng.integers(0, n - L + 1))
        if all(abs(p - q) >= L for q in starts):
            starts.append(p)
    flips = set()
    for p in starts:
        flips.update(burst(rng, n, L, style, start=p).tolist())
    return np.array(sorted(flips), dtype=np.int64)


def apply(bits, flips):
    out = bits.copy()
    out[flips] ^= 1
    return out
