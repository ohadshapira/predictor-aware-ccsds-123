"""Exploratory test (not part of a frozen protocol): does the diagonal pass shorten the search more on larger crops, or when
consecutive anchors (reference columns) are further apart than ten columns?

Every trial takes one seeded crop and one seeded stream error and runs the final receiver (24+8 record, two confirmation rows,
backtracking, second pass) on the SAME received stream with the diagonal pass on and off, for every anchor stride. The compressed
stream does not depend on the anchor stride (the anchors are only in the records), so the strides are compared on identical bits.

    python CEAS/tools/exp_diag_scaling.py single  [--trials 40] [--workers 11]     # all shapes x all strides, one bit flip
    python CEAS/tools/exp_diag_scaling.py burst10 [--trials 10] [--workers 11]     # subset, bursts of ten bits
    python CEAS/tools/exp_diag_scaling.py wide    [--trials 60] [--workers 11]     # wider crops, one bit flip
    python CEAS/tools/exp_diag_scaling.py long --trials 150 ; ... long_burst --trials 25    # confirmation, seed 103

The paper reports the part "long" (Section 3.7, "later run"; results/E_X_diagscale_long). The results of the part
"long_burst" are in results/E_X_diagscale_long_burst; the paper does not report them. The results of the other parts are not part
of the repository.

Output: results/E_X_diagscale_<part>/trials.csv (one row per trial x stride x diag on/off).
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import backtrack, codec as C, data, errors, metadata, stream  # noqa: E402
from edac_v2 import experiment as X  # noqa: E402

SEED = 101                     # seed of the exploratory parts
SCENES = ['ksc', 'pavia', 'cuprite', 'yellowstone_sc00', 'yellowstone_sc03', 'yellowstone_sc10', 'yellowstone_sc11',
          'yellowstone_sc18', 'hawaii', 'maine', 'casi_t0180', 'casi_t0477']          # all scenes with >= 307 rows and columns
PARAMS = C.CodecParams(P=3, omega=4, vmin=6, vmax=9, crc_width=24, crc_poly=0x864CFB, ref_bits=8)
BASE = {'step6': 'protected_only', 'tau': None, 'L2max': 6, 'Lsame': 2, '_backtrack': 2, '_bt_budget': 20_000_000,
        '_two_pass': True}
CONFIRM = 2
# (ny, nx): prime widths, so that every stride < nx visits every column
SHAPES = {'single': [(53, 53), (101, 101), (151, 151), (211, 211), (307, 307), (101, 211), (101, 307), (211, 101), (307, 101)],
          'burst10': [(53, 53), (101, 101), (211, 211)],
          # added after the first two parts (17.12.2026), to test whether wider crops save more; a scene is used only if the crop
          # fits (CASI is 405/406 columns wide, KSC, Cuprite and Hawaii 614)
          'wide': [(401, 401), (101, 509), (101, 677)],
          # long confirmation run on a NEW seed (17.12.2026), fixed before its trials: all shapes above plus 211 x 677, two more
          # strides, 150 trials per scene (one bit flip) and 25 per scene (bursts of ten bits)
          'long': [(53, 53), (101, 101), (151, 151), (211, 211), (307, 307), (401, 401), (101, 211), (101, 307), (101, 509),
                   (101, 677), (211, 677), (307, 101)],
          'long_burst': [(101, 101), (211, 211), (101, 307)]}
STRIDES = {'single': [3, 5, 10, 15, 20, 25], 'burst10': [5, 10, 20], 'wide': [3, 5, 10, 15, 20, 25],
           'long': [3, 5, 10, 15, 20, 25, 30, 40], 'long_burst': [5, 10, 20, 30]}
SCENARIO = {'single': 'single', 'burst10': 'burst10', 'wide': 'single', 'long': 'single', 'long_burst': 'burst10'}
PART_SEED = {'long': 103, 'long_burst': 103}     # the other parts use SEED


def first_wrong(s, rx, shape):
    n = int(np.prod(shape))
    d0 = np.zeros(shape, np.int64); d1 = np.zeros(shape, np.int64)
    n0 = C.entropy_decode(s.bits, s.nbits, s.par, d0, np.zeros(n + 1, np.int64))
    n1 = C.entropy_decode(rx, rx.shape[0], s.par, d1, np.zeros(n + 1, np.int64))
    w = np.nonzero((d1 != d0).ravel()[:min(n0, n1)])[0]
    return int(w[0]) if len(w) else -1


def run_job(args):
    scene, di, trial, scen, shape, strides = args[:6]
    seed = args[6] if len(args) > 6 else SEED
    ny, nx = shape
    nz = 6
    sc_idx = list(X.SCENARIOS).index(scen)
    rng_crop = np.random.default_rng(np.random.SeedSequence([seed, di, trial, 0, ny, nx]))
    rng_err = np.random.default_rng(np.random.SeedSequence([seed, di, trial, 1, sc_idx, ny, nx]))
    cube, origin = data.random_crop(rng_crop, scene, ny, nx, nz)
    s0 = stream.encode(cube, PARAMS, ref_stride=10)
    flips = X.SCENARIOS[scen][1](rng_err, s0.nbits)
    rx = errors.apply(s0.bits, flips)
    fw = first_wrong(s0, rx, (nz, ny, nx))
    rows = []
    for stride in strides:
        s = stream.encode(cube, PARAMS, ref_stride=stride)
        assert np.array_equal(s.bits, s0.bits)
        meta, _ = metadata.build(s, True)
        for diag in ('auto', False):
            kw = dict(BASE)
            kw.pop('_backtrack'); kw.pop('_two_pass')
            kw['diag'] = diag
            r = backtrack.recover_two_pass(rx, s.shape, PARAMS, meta, s.ref_cols, depth=2, Lmax=10, confirm=CONFIRM,
                                           bt_budget=int(BASE['_bt_budget'] * 101 / nx), **{k: v for k, v in kw.items() if k != '_bt_budget'})
            exact = bool(np.array_equal(r['bits'], s.bits))
            dg = r['diag'][0] if r.get('diag') else None
            row = {'scene': scene, 'seed': seed, 'trial': trial, 'scenario': scen, 'ny': ny, 'nx': nx, 'stride': stride, 'diag': int(diag == 'auto'),
                   'flip0': int(flips[0]), 'n_flips': len(flips), 'fw_row': fw // nx if fw >= 0 else -1,
                   'fw_col': fw % nx if fw >= 0 else -1, 'status': r['status'], 'exact': int(exact),
                   'outcome': X.classify(len(flips), exact, r['status']), 'hyp': int(r['tested']),
                   'n_events': len(r['events'])}
            if dg is not None:
                row.update(g_fail=dg['g_fail'], aligned=dg['aligned'], ran=dg['ran'], applied=dg['applied'], d_star=dg['d_star'],
                           c_max=dg['c_max'], span_full=dg['span_full'], span_narrow=dg['span_narrow'], fallback=dg['fallback'],
                           r_fail=dg['g_fail'] % ny)
                if dg['applied'] and fw >= 0:
                    row['loc_ok'] = int(fw // nx == dg['g_fail'] and fw % nx <= dg['c_max'] and int(flips[0]) <= dg['p_hi2'])
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=list(SHAPES))
    ap.add_argument('--trials', type=int, default=40, help='trials per scene and shape')
    ap.add_argument('--workers', type=int, default=11)
    a = ap.parse_args()
    out = REPO / 'results' / f'E_X_diagscale_{a.part}'
    out.mkdir(parents=True, exist_ok=True)
    scen, seed = SCENARIO[a.part], PART_SEED.get(a.part, SEED)
    dims = {sc: data.load_scene(sc)[0].shape for sc in SCENES}
    jobs = [(sc, di, t, scen, sh, STRIDES[a.part], seed) for sh in SHAPES[a.part] for di, sc in enumerate(SCENES)
            if dims[sc][1] >= sh[0] and dims[sc][2] >= sh[1] for t in range(a.trials)]
    rows = []
    part_f = out / 'trials_partial.csv'
    if part_f.exists():                      # resume: keep the finished trials, run the others
        rows = pd.read_csv(part_f).to_dict('records')
        done = {(r['scene'], int(r['trial']), int(r['ny']), int(r['nx'])) for r in rows}
        jobs = [j for j in jobs if (j[0], j[2], j[4][0], j[4][1]) not in done]
        print('resuming:', len(done), 'trials done,', len(jobs), 'to run', flush=True)
    cost = {'single': 1, 'burst10': 50}
    jobs.sort(key=lambda j: -cost[j[3]] * j[4][0] * j[4][1])
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            rows.extend(f.result())
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                pd.DataFrame(rows).to_csv(out / 'trials_partial.tmp', index=False)
                for k in range(30):                  # the file can be locked for a moment (indexer, virus scan, a viewer)
                    try:
                        (out / 'trials_partial.tmp').replace(part_f)
                        break
                    except PermissionError:
                        time.sleep(2)
                print(f'{i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    pd.DataFrame(rows).to_csv(out / 'trials.csv', index=False)
    print('done', len(rows), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
