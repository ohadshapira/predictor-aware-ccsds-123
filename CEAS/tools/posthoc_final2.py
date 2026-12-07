"""Post-hoc checks of the final run (results/E_N_*). They are not part of the frozen protocol; the receiver code is unchanged.

  silent       repeats the silent failures of the full-width run with the final receiver and compares the corrected stream with
               the transmitted one (as diag_silent.py)            ->  results/E_N_posthoc/silent_failures.csv
  nobacktrack  repeats every trial with protected records in which backtracking restored the stream, without backtracking.
               In backtrack.recover_two_pass removing backtracking can change the outcome of no other trial: without it the
               first pass ends in the same way as when backtracking finds no alternative, and the second pass starts again from
               the received stream.                               ->  results/E_N_posthoc/no_backtracking.csv
  desync       decodes the received stream of every trial with one flipped bit (protected records), without the recovery, and
               counts the trials in which the flip desynchronized the entropy decoder, that is, in which the indices of the
               next row are wrong (as analyze_propagation.py)     ->  results/E_N_posthoc/desync.csv

    python CEAS/tools/posthoc_final2.py silent | nobacktrack | desync   [--workers 6]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_final2 as F  # noqa: E402
from edac_v2 import backtrack, codec as C, data, errors, experiment as X, metadata, stream  # noqa: E402

OUT = F.RES / 'E_N_posthoc'


def nobacktrack(a):
    part, ds, sc, t = a
    if part == 'full':
        j = F.job(ds, list(F.FULL).index(ds), t, F.SEED_FULL, sc, F.FULL[ds], _backtrack=0)
    else:
        j = F.job(ds, F.ALL19.index(ds), t, F.SEED_CROP, sc, 101, _backtrack=0)
    r = X.run_trial(j)[0]
    return {'part': part, **{k: r[k] for k in ('dataset', 'scenario', 'trial', 'stream_flips', 'stream_bits', 'outcome', 'receiver_status',
                                               'second_pass', 'hypotheses_tested', 'recover_seconds')}}


def silent(r):
    nz, ny, nx = int(r['nz']), int(r['ny']), int(r['nx'])
    z0, y0, x0 = int(r['crop_z0']), int(r['crop_y0']), int(r['crop_x0'])
    scene, _ = data.load_scene(r['dataset'])
    cube = np.ascontiguousarray(scene[z0:z0 + nz, y0:y0 + ny, x0:x0 + nx]).astype(np.int64)
    s = stream.encode(cube, F.PARAMS)
    fl = np.array([int(v) for v in str(r['stream_flips']).split()])
    meta, _ = metadata.build(s, True)
    kw = {k: v for k, v in F.BASE.items() if not k.startswith('_')}
    q = backtrack.recover_two_pass(errors.apply(s.bits, fl), s.shape, F.PARAMS, meta, s.ref_cols, depth=F.BASE['_backtrack'], Lmax=10,
                                   confirm=F.CONFIRM, bt_budget=int(F.BASE['_bt_budget'] * 101 / nx), **kw)
    assert s.nbits == int(r['stream_bits']) and q['tested'] == int(r['hypotheses_tested']) and q['status'] == r['receiver_status']
    n, g = cube.size, lambda z, y: int(z) * ny + int(y)
    d0, d1 = np.zeros(s.shape, np.int64), np.zeros(s.shape, np.int64)
    C.entropy_decode(s.bits, s.nbits, s.par, d0, np.zeros(n + 1, np.int64))
    C.entropy_decode(q['bits'], q['bits'].shape[0], s.par, d1, np.zeros(n + 1, np.int64))
    wi = np.argwhere(d0 != d1)
    rec, _, _ = stream.decode_full(q['bits'], s.shape, F.PARAMS)
    ws = np.argwhere(rec != cube)
    rows = sorted({g(z, y) for z, y, _ in wi})
    return {'dataset': r['dataset'], 'scenario': r['scenario'], 'trial': int(r['trial']), 'nx': nx, 'rows': nz * ny,
            'row_of_first_flip': int(np.searchsorted(s.row_start, fl[0], side='right') - 1), 'g_fail': int(q['events'][0]['g_fail']),
            'n_events': len(q['events']), 'joint': any(bool(e.get('kind')) for e in q['events']),
            'n_admissible': int(q['events'][0]['n_pass']), 'n_wrong_indices': len(wi), 'rows_with_wrong_indices': len(rows),
            'first_wrong_row': rows[0], 'first_wrong_col': int(wi[0][2]), 'ref_col': int(s.ref_cols[rows[0]]),
            'n_wrong_samples': len(ws), 'rows_with_wrong_samples': len({g(z, y) for z, y, _ in ws}),
            'wrong_reference_samples': sum(int(x) == int(s.ref_cols[g(z, y)]) for z, y, x in ws)}


def desync(a):
    """All trials of one scene and part. A flip in the last row of the cube has no next row and is counted as not desynchronized."""
    part, rows = a
    scene, _ = data.load_scene(rows[0]['dataset'])
    out = []
    for r in rows:
        nz, ny, nx = int(r['nz']), int(r['ny']), int(r['nx'])
        z0, y0, x0 = int(r['crop_z0']), int(r['crop_y0']), int(r['crop_x0'])
        cube = np.ascontiguousarray(scene[z0:z0 + nz, y0:y0 + ny, x0:x0 + nx]).astype(np.int64)
        s = stream.encode(cube, F.PARAMS)
        fl = np.array([int(v) for v in str(r['stream_flips']).split()])
        assert s.nbits == int(r['stream_bits']) and len(fl) == 1
        n = cube.size
        d0, d1 = np.zeros(s.shape, np.int64), np.zeros(s.shape, np.int64)
        assert C.entropy_decode(s.bits, s.nbits, s.par, d0, np.zeros(n + 1, np.int64)) == n
        rx = errors.apply(s.bits, fl)
        count = C.entropy_decode(rx, rx.shape[0], s.par, d1, np.zeros(n + 1, np.int64))
        wrong = (d1 != d0).ravel()
        wrong[count:] = True                                  # samples that could not be decoded count as wrong
        g = int(np.nonzero(wrong)[0][0]) // nx
        out.append({'part': part, 'dataset': r['dataset'], 'trial': int(r['trial']), 'outcome': r['outcome'], 'row': g,
                    'last_row': int(g == nz * ny - 1), 'n_wrong_indices': int(wrong.sum()),
                    'desync': int(wrong[(g + 1) * nx:(g + 2) * nx].any())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['silent', 'nobacktrack', 'desync'])
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    D = {p: pd.read_csv(F.RES / f'E_N_{p}/trials.csv') for p in ('full', 'crop')}
    D = {p: d[d.protected_metadata == 1] for p, d in D.items()}
    if a.step == 'desync':
        jobs = [(p, g.to_dict('records')) for p, d in D.items() for _, g in d[d.scenario == 'single'].groupby('dataset')]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            T = pd.DataFrame([r for rows in ex.map(desync, jobs) for r in rows])
        OUT.mkdir(exist_ok=True)
        T.to_csv(OUT / 'desync.csv', index=False)
        print(T.groupby(['part', 'outcome'])[['trial', 'desync', 'last_row']].agg({'trial': 'size', 'desync': 'sum', 'last_row': 'sum'}))
        return
    if a.step == 'silent':
        assert not (D['crop'].outcome == 'miscorrected').any()
        fn, jobs, name = silent, D['full'][D['full'].outcome == 'miscorrected'].to_dict('records'), 'silent_failures.csv'
    else:
        fn, name = nobacktrack, 'no_backtracking.csv'
        jobs = [(p, r.dataset, r.scenario, int(r.trial)) for p, d in D.items() for r in d[d.backtracked == 1].itertuples()]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        T = pd.DataFrame(list(ex.map(fn, jobs)))
    OUT.mkdir(exist_ok=True)
    T.to_csv(OUT / name, index=False)
    print(T.T.to_string() if a.step == 'silent' else T.drop(columns='stream_flips').to_string(index=False))


if __name__ == '__main__':
    main()
