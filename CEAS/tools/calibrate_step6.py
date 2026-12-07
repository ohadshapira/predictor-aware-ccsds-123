"""Calibration of the Step-6 plausibility threshold on SEPARATE trials (seed 3; the evaluation uses seed 2).

For every correction the receiver applies we record the residual-cost ratio  r = cost(checked rows after correction) / (mean cost of
the preceding verified rows of the same band x number of checked rows)  and whether the correction was right (all flipped bits are
true errors). The distribution of r for right and wrong corrections decides the threshold tau (reject if r > 1 + tau).

    python CEAS/tools/calibrate_step6.py [--trials 40] [--workers 8]   -> results/analysis/step6_calibration.csv
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, data, errors, experiment as E, metadata, recover, stream  # noqa: E402

SEED = 3
DATASETS = ['indian_pines', 'salinas', 'ksc', 'pavia', 'cuprite', 'botswana']
SCENARIOS = ['single', 'burst4', 'burst10_paper', 'burst10', 'k2', 'k3', 'mburst2_L8']


def job(args):
    ds, di, t, sc = args
    params = C.CodecParams(omega=4, vmin=6, vmax=9)
    sc_idx = list(E.SCENARIOS).index(sc)
    rc = np.random.default_rng(np.random.SeedSequence([SEED, di, t, 0]))
    re = np.random.default_rng(np.random.SeedSequence([SEED, di, t, 1, sc_idx]))
    cube, _ = data.random_crop(rc, ds, 101, 101, 6)
    s = stream.encode(cube, params)
    flips = E.SCENARIOS[sc][1](re, s.nbits)
    meta, _ = metadata.build(s, True)
    r = recover.recover(errors.apply(s.bits, flips), s.shape, params, meta, s.ref_cols, step6=True, tau=None)
    true = set(int(f) for f in flips)
    rows = []
    for e in r['events']:
        rows.append({'dataset': ds, 'scenario': sc, 'trial': t, 'kind': e.get('kind') or 'single', 'L': e['L'],
                     'n_flips': len(e['flips']), 'ratio': e.get('ratio'), 'correct': int(set(int(f) for f in e['flips']) <= true),
                     'n_pass': e['n_pass']})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=40)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    jobs = [(d, i, t, sc) for i, d in enumerate(DATASETS) for sc in SCENARIOS for t in range(a.trials)]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for rr in ex.map(job, jobs, chunksize=2):
            rows.extend(rr)
    df = pd.DataFrame(rows)
    out = REPO / 'results' / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'step6_calibration.csv', index=False)
    d = df.dropna(subset=['ratio'])
    print(len(df), 'corrections;', len(d), 'with a reference cost')
    print(d.groupby(['kind', 'correct']).ratio.describe(percentiles=[.5, .9, .99, .999]).round(3).to_string())


if __name__ == '__main__':
    main()
