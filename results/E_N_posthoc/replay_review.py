"""Post-hoc checks for the external review. Reads results/E_N_*, writes only to the scratchpad. Receiver code unchanged."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r'C:\Users\Owner\PycharmProjects\predictor-aware-ccsds-123')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / 'CEAS' / 'tools'))
import run_final2 as F  # noqa: E402
from edac_v2 import backtrack, codec as C, data, errors, experiment as X, metadata, stream  # noqa: E402


def nobt(a):
    part, ds, sc, t = a
    if part == 'full':
        j = F.job(ds, list(F.FULL).index(ds), t, F.SEED_FULL, sc, F.FULL[ds], _backtrack=0)
    else:
        j = F.job(ds, F.ALL19.index(ds), t, F.SEED_CROP, sc, 101, _backtrack=0)
    r = X.run_trial(j)[0]
    return {'part': part, **{k: r[k] for k in ('dataset', 'scenario', 'trial', 'stream_flips', 'stream_bits', 'outcome', 'receiver_status',
                                             'second_pass', 'hypotheses_tested', 'recover_seconds')}}


def silent(a):
    """Repeat a silent failure with the final receiver and compare the corrected with the transmitted stream (as diag_silent.py)."""
    ds, sc, t, z0, y0, x0, nz, ny, nx, flips, nbits, hyp = a
    scene, _ = data.load_scene(ds)
    cube = np.ascontiguousarray(scene[z0:z0 + nz, y0:y0 + ny, x0:x0 + nx]).astype(np.int64)
    s = stream.encode(cube, F.PARAMS)
    assert s.nbits == nbits
    fl = np.array([int(v) for v in flips.split()])
    meta, _ = metadata.build(s, True)
    kw = {k: v for k, v in F.BASE.items() if not k.startswith('_')}
    r = backtrack.recover_two_pass(errors.apply(s.bits, fl), s.shape, F.PARAMS, meta, s.ref_cols, depth=F.BASE['_backtrack'], Lmax=10,
                                   confirm=F.CONFIRM, bt_budget=int(F.BASE['_bt_budget'] * 101 / nx), **kw)
    out, n = r['bits'], cube.size
    d0 = np.zeros(s.shape, np.int64); d1 = np.zeros(s.shape, np.int64)
    C.entropy_decode(s.bits, s.nbits, s.par, d0, np.zeros(n + 1, np.int64))
    C.entropy_decode(out, out.shape[0], s.par, d1, np.zeros(n + 1, np.int64))
    wi = np.argwhere(d0 != d1)
    rec, _, _ = stream.decode_full(out, s.shape, F.PARAMS)
    ws = np.argwhere(rec != cube)
    g = lambda z, y: int(z) * ny + int(y)
    ri = sorted({g(z, y) for z, y, _ in wi}); rs = sorted({g(z, y) for z, y, _ in ws})
    same_ref = [int(rec[z, y, s.ref_cols[g(z, y)]]) == int(cube[z, y, s.ref_cols[g(z, y)]]) for z in range(nz) for y in range(ny)]
    low8 = [(int(rec[z, y, s.ref_cols[g(z, y)]]) & 255) == (int(cube[z, y, s.ref_cols[g(z, y)]]) & 255) for z in range(nz) for y in range(ny)]
    return {'dataset': ds, 'scenario': sc, 'trial': t, 'same_hypotheses_as_run': r['tested'] == hyp, 'status': r['status'],
            'true_flips': fl.tolist(), 'applied_flips': [sorted(int(v) for v in e['flips']) for e in r['events']],
            'kinds': [e.get('kind') for e in r['events']], 'g_fail': [e['g_fail'] for e in r['events']],
            'n_pass': [e['n_pass'] for e in r['events']], 'row_of_true_flip': int(np.searchsorted(s.row_start, fl[0], side='right') - 1),
            'false_alarms': list(r['false_alarms']), 'rows': nz * ny, 'n_wrong_indices': len(wi), 'rows_with_wrong_indices': ri,
            'first_wrong_col': int(wi[0][2]) if len(wi) else None, 'ref_col': int(s.ref_cols[ri[0]]) if ri else None, 'nx': nx,
            'n_wrong_samples': len(ws), 'rows_with_wrong_samples': len(rs), 'wrong_reference_samples': same_ref.count(False),
            'wrong_reference_low8': low8.count(False)}


def main():
    D = {'full': pd.read_csv(F.RES / 'E_N_full/trials.csv'), 'crop': pd.read_csv(F.RES / 'E_N_crop/trials.csv')}
    jobs = [(p, r.dataset, r.scenario, int(r.trial)) for p, d in D.items() for r in d[(d.backtracked == 1) & (d.protected_metadata == 1)].itertuples()]
    S = D['full'][D['full'].outcome == 'miscorrected']
    sj = [(r.dataset, r.scenario, int(r.trial), int(r.crop_z0), int(r.crop_y0), int(r.crop_x0), int(r.nz), int(r.ny), int(r.nx),
           r.stream_flips, int(r.stream_bits), int(r.hypotheses_tested)) for r in S.itertuples()]
    with ProcessPoolExecutor(max_workers=6) as ex:
        sf = [ex.submit(silent, a) for a in sj]
        nb = [ex.submit(nobt, a) for a in jobs]
        for f in sf:
            for k, v in f.result().items():
                print(f'  {k}: {v}')
            print(flush=True)
        rows = [f.result() for f in nb]
    N = pd.DataFrame(rows)
    N.to_csv(OUT / 'review_no_backtracking.csv', index=False)
    B = pd.concat([d.assign(part=p) for p, d in D.items()])
    B = B[B.protected_metadata == 1]
    M = N.merge(B, on=['part', 'dataset', 'scenario', 'trial'], suffixes=('', '_final'), validate='one_to_one')
    assert len(M) == len(N) and (M.stream_flips.astype(str) == M.stream_flips_final.astype(str)).all() and (M.stream_bits == M.stream_bits_final).all()
    print(M[['part', 'dataset', 'scenario', 'trial', 'outcome_final', 'outcome', 'receiver_status', 'second_pass', 'hypotheses_tested']].to_string(index=False))


if __name__ == '__main__':
    main()
