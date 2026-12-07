"""Where do the silent failures (miscorrections) come from?

For every miscorrected trial of the main runs (E_A_s6, E_A2_s6, E_Bstream_s6; protected records) the trial is run again with the
same crop, errors and receiver, and the corrected stream is compared with the transmitted one:
  - the mapped indices (entropy decoding of both streams): which rows and columns differ
  - the reconstructed samples: how many are wrong, in which rows, and whether a reference sample of the record is among them
  - the position of the failing row relative to the end of the cube (no confirmation row after the last rows)
  - the reference column of the row versus the first wrong index (a wrong index after the reference column cannot change the
    reference sample of its own row)
Output: results/analysis/silent_failures.csv and a summary on stdout.

    python CEAS/tools/diag_silent.py [--workers 3]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, data, errors, metadata, recover, stream  # noqa: E402
from edac_v2.experiment import SCENARIOS  # noqa: E402

RES = REPO / 'results'
RUNS = ['E_A_s6', 'E_A2_s6', 'E_Bstream_s6']


def one(args):
    run, ds, di, trial, seed, scen, crop, ar = args
    params = C.CodecParams(P=ar['P'], omega=4, vmin=6, vmax=9)
    sc_idx = list(SCENARIOS).index(scen)
    nz, ny, nx = crop
    rng_crop = np.random.default_rng(np.random.SeedSequence([seed, di, trial, 0]))
    rng_err = np.random.default_rng(np.random.SeedSequence([seed, di, trial, 1, sc_idx]))
    cube, _ = data.random_crop(rng_crop, ds, ny, nx, nz)
    s = stream.encode(cube, params)
    flips = SCENARIOS[scen][1](rng_err, s.nbits)
    rx = errors.apply(s.bits, flips)
    meta, _ = metadata.build(s, True)
    r = recover.recover(rx, s.shape, params, meta, s.ref_cols, Lmax=ar['Lmax'], confirm=ar['confirm'], step6=True, tau=ar['tau'],
                        L2max=ar['L2max'], Lsame=ar['Lsame'], diag='auto')
    out = r['bits']
    if np.array_equal(out, s.bits):
        return None
    n = cube.size
    d0 = np.zeros(s.shape, np.int64); d1 = np.zeros(s.shape, np.int64)
    C.entropy_decode(s.bits, s.nbits, s.par, d0, np.zeros(n + 1, np.int64))
    C.entropy_decode(out, out.shape[0], s.par, d1, np.zeros(n + 1, np.int64))
    di_idx = np.argwhere(d0 != d1)                          # (z, y, x) of wrong mapped indices
    rec, _, _ = stream.decode_full(out, s.shape, params)
    ws = np.argwhere(rec != cube)
    g_of = lambda z, y: int(z) * ny + int(y)
    rows_idx = sorted({g_of(z, y) for z, y, _ in di_idx})
    rows_smp = sorted({g_of(z, y) for z, y, _ in ws})
    ref_hit = any(int(x) == int(s.ref_cols[g_of(z, y)]) for z, y, x in ws)
    diff_bits = np.nonzero(out != s.bits)[0]
    ev = r['events']
    g_fail = [e['g_fail'] for e in ev]
    first_wrong = di_idx[0] if len(di_idx) else None
    after_ref = bool(first_wrong is not None and first_wrong[2] > s.ref_cols[g_of(first_wrong[0], first_wrong[1])])
    return {'run': run, 'dataset': ds, 'scenario': scen, 'trial': trial, 'rows': nz * ny,
            'true_flips': len(flips), 'applied_flips': sum(len(e['flips']) for e in ev), 'stream_bits_differing': len(diff_bits),
            'n_wrong_indices': len(di_idx), 'rows_with_wrong_indices': len(rows_idx),
            'first_row_wrong_index': rows_idx[0] if rows_idx else -1, 'last_row_wrong_index': rows_idx[-1] if rows_idx else -1,
            'rows_from_end': (nz * ny - 1 - rows_idx[0]) if rows_idx else -1,
            'wrong_index_after_ref_col': after_ref,
            'n_wrong_samples': len(ws), 'rows_with_wrong_samples': len(rows_smp), 'reference_sample_wrong': ref_hit,
            'max_abs_error': int(np.abs(rec - cube).max()), 'n_pass_at_accepted_L': max([e['n_pass'] for e in ev], default=0),
            'joint': any(e.get('kind') for e in ev), 'g_fail': g_fail[0] if g_fail else -1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    jobs = []
    for run in RUNS:
        ar = json.loads((RES / run / 'manifest.json').read_text())['args']
        df = pd.read_csv(RES / run / 'trials.csv')
        for _, r in df[(df.outcome == 'miscorrected') & (df.protected_metadata == 1)].iterrows():
            jobs.append((run, r.dataset, ar['datasets'].index(r.dataset), int(r.trial), ar['seed'], r.scenario, tuple(ar['crop']), ar))
    print(len(jobs), 'miscorrected trials', flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [x for x in ex.map(one, jobs) if x]
    D = pd.DataFrame(rows)
    D.to_csv(RES / 'analysis/silent_failures.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(D.describe(include='all').T[['count', 'mean', 'min', '50%', 'max']].to_string())
    print('in the last 3 rows:', int((D.rows_from_end <= 2).sum()), 'of', len(D))
    print('wrong indices in one row only:', int((D.rows_with_wrong_indices == 1).sum()))
    print('wrong index after the reference column:', int(D.wrong_index_after_ref_col.sum()))
    print('a reference sample is wrong:', int(D.reference_sample_wrong.sum()))
    print('wrong samples <= 10:', int((D.n_wrong_samples <= 10).sum()), ' median', D.n_wrong_samples.median())


if __name__ == '__main__':
    main()
