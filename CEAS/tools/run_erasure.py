"""Erasure of E consecutive bits at a KNOWN position (their values are unknown to the receiver).

This is the situation of a short loss that the link layer reports (for example a damaged symbol): position and length are known,
the content is not. The erased bits are replaced by random bits; the receiver may flip any subset of the erased positions. It
uses the same checks and the same search as for flip errors, with the hypotheses restricted to bursts that start inside the
erased window (a burst may end after the window, which makes the search slightly larger than necessary).

    python CEAS/tools/run_erasure.py [--trials 40] [--out results/E_H_erasure]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, data, metadata, recover, stream  # noqa: E402
from edac_v2.experiment import wilson  # noqa: E402

DATASETS = ['indian_pines', 'salinas', 'ksc', 'pavia', 'cuprite', 'botswana']
PARAMS = C.CodecParams(omega=4, vmin=6, vmax=9)


def trial(args):
    ds, di, t, E, seed = args
    rng_crop = np.random.default_rng(np.random.SeedSequence([seed, di, t, 0]))
    rng_err = np.random.default_rng(np.random.SeedSequence([seed, di, t, 1, E]))
    cube, _ = data.random_crop(rng_crop, ds, 101, 101, 6)
    s = stream.encode(cube, PARAMS)
    meta, _ = metadata.build(s, True)
    q = int(rng_err.integers(0, s.nbits - E))
    rx = s.bits.copy()
    rx[q:q + E] = rng_err.integers(0, 2, E, dtype=np.uint8)
    flips = np.nonzero(rx != s.bits)[0]
    if len(flips) == 0:
        return None
    nz, ny, nx = s.shape
    ng = nz * ny
    par = s.par
    recon = np.zeros(s.shape, np.int64); dcen = np.zeros(s.shape, np.int64)
    st = np.zeros(3, np.int64); W = np.zeros(3 + PARAMS.P, np.int64)
    cp_pos = np.zeros(ng, np.int64); cp_sig = np.zeros(ng, np.int64); cp_gam = np.zeros(ng, np.int64)
    cp_W = np.zeros((ng, 3 + PARAMS.P), np.int64)
    verified = np.zeros(ng, np.uint8); info = np.zeros(2, np.int64)
    mvalid = meta.valid.astype(np.uint8).copy(); mtref = meta.tref.astype(np.int64); mcrc = meta.crc.astype(np.int64)
    t0 = time.time()
    bits = rx.copy()
    tested = 0
    outcome = 'unrecovered'
    for _ in range(4):                                           # the window can touch two rows: at most a few cycles
        st[:] = 0; W[:] = 0
        g_fail = C.scan_rows(bits, bits.shape[0], par, 0, st, W, recon, dcen, s.ref_cols, mvalid, mtref, mcrc, ng, cp_pos, cp_sig,
                             cp_gam, cp_W, verified, info)
        if g_fail < 0:
            outcome = 'exact' if np.array_equal(bits, s.bits) else 'miscorrected'
            break
        ok_rows = np.nonzero(verified[:g_fail])[0]
        g_s = int(ok_rows[-1]) + 1 if len(ok_rows) else 0
        p_lo = int(cp_pos[g_s]); p_hi = int(info[1]) if info[0] == 0 else bits.shape[0] - 1
        lo, hi = max(p_lo, q), min(p_hi, q + E - 1)
        if lo > hi:
            break
        res = np.zeros(6, np.int64)
        C.search_burst_hypotheses(bits, bits.shape[0], par, g_s, min(g_fail + 1, ng - 1), lo, hi, E, 20_000_000, cp_pos, cp_sig,
                                  cp_gam, cp_W, recon, dcen, s.ref_cols, mvalid, mtref, mcrc, res)
        tested += int(res[4])
        if res[3] == 0:
            break
        bits[C.flips_of(int(res[0]), int(res[1]), int(res[2]))] ^= 1
    return {'dataset': ds, 'trial': t, 'E': E, 'flipped_bits': len(flips), 'outcome': outcome, 'hypotheses_tested': tested,
            'seconds': time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=40)
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--lengths', type=int, nargs='+', default=[4, 8, 12, 16, 20])
    ap.add_argument('--out', default='results/E_H_erasure')
    a = ap.parse_args()
    jobs = [(ds, di, t, E, a.seed) for E in a.lengths for di, ds in enumerate(DATASETS) for t in range(a.trials)]
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(trial, jobs, chunksize=2)):
            if r:
                rows.append(r)
            if (i + 1) % 100 == 0:
                print(f'{i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'trials.csv', index=False)
    for E, g in df.groupby('E'):
        k = int((g.outcome == 'exact').sum()); lo, hi = wilson(k, len(g))
        print(f'E={E}: {len(g)} trials, exact {100 * k / len(g):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}], median hypotheses {g.hypotheses_tested.median():.0f}')


if __name__ == '__main__':
    main()
