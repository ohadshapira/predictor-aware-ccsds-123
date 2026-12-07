"""Evaluation of the FINAL receiver on fresh seeds.

Final receiver = the receiver of Section 2.5 (row checks, diagonal pass, bit-level search, joint search for two clusters)
with two confirmation rows and backtracking (edac_v2/backtrack.py: depth 2, six alternatives per withdrawn correction). The
computation that backtracking may spend per failure is fixed in decoded samples: 2*10^7 hypotheses for rows of 101 samples, i.e.
2*10^7 * 101 / width hypotheses for rows of another width (a hypothesis decodes rows whose cost is proportional to the width).

  crop   seed 31: crops of 6 x 101 x 101 samples
         19 scenes x {single, burst10_paper} x 100 trials
          6 benchmark scenes x {burst4, burst8, burst10, k2, k3, k5, mburst2_L8, mburst3_L8} x 100 trials
          6 benchmark scenes x {meta1, meta2, single+meta1, single+meta2} x 100 trials, plain AND protected records
  full   seed 41: crops of 6 bands x 101 rows x the full width of 12 scenes
         {single, burst4, burst8, burst10, burst10_paper} x 50 trials, protected records

Results are written incrementally (trials_partial.csv) and a crashed trial is reported, never dropped silently.

    python CEAS/tools/run_final.py [--workers 9] [--part crop|full|both] [--record 24_8|16_16]   (16_16 reproduces E_K_final_*)
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, experiment as X  # noqa: E402

RECORDS = {'16_16': dict(crc_width=16, crc_poly=0x1021, ref_bits=16),          # record of the first revision (E_K_final_*)
           '24_8': dict(crc_width=24, crc_poly=0x864CFB, ref_bits=8)}           # record of the final paper (E_M_final24_*)
PREFIX = {'16_16': 'E_K_final', '24_8': 'E_M_final24'}
PARAMS = C.CodecParams(P=3, omega=4, vmin=6, vmax=9)
PD = {k: getattr(PARAMS, k) for k in PARAMS.__dataclass_fields__}
FULL_N = {'single': 50, 'burst4': 50, 'burst10': 50, 'burst8': 25, 'burst10_paper': 25}   # trials per scene at full width


def set_record(name):
    global PARAMS, PD
    PARAMS = C.CodecParams(P=3, omega=4, vmin=6, vmax=9, **RECORDS[name])
    PD = {k: getattr(PARAMS, k) for k in PARAMS.__dataclass_fields__}
FINAL = {'step6': 'protected_only', 'tau': None, 'L2max': 6, 'Lsame': 2, 'diag': 'auto', '_backtrack': 2, '_bt_budget': 20_000_000}
CONFIRM = 2

ALL19 = ['indian_pines', 'salinas', 'ksc', 'pavia', 'cuprite', 'botswana', 'yellowstone_sc00', 'yellowstone_sc03', 'yellowstone_sc10',
         'yellowstone_sc11', 'yellowstone_sc18', 'hawaii', 'maine', 'casi_t0180', 'casi_t0477', 'hyperion_cuprite', 'hyperion_ertaale',
         'hyperion_lakemonona', 'hyperion_mtsthelens']
BENCH = ['indian_pines', 'salinas', 'ksc', 'pavia', 'cuprite', 'botswana']
FULL = {'indian_pines': 145, 'salinas': 217, 'botswana': 256, 'hyperion_cuprite': 256, 'casi_t0180': 405, 'ksc': 614, 'hawaii': 614,
        'cuprite': 614, 'yellowstone_sc00': 677, 'yellowstone_sc03': 680, 'maine': 680, 'pavia': 715}


def jobs_crop():
    J = []
    for di, ds in enumerate(ALL19):
        for sc in ('single', 'burst10_paper'):
            J += [(ds, di, t, 31, sc, (6, 101, 101), 10, CONFIRM, PD, dict(FINAL, _protected_only=True)) for t in range(100)]
    for ds in BENCH:
        di = ALL19.index(ds)
        for sc in ('burst4', 'burst8', 'burst10', 'k2', 'k3', 'k5', 'mburst2_L8', 'mburst3_L8'):
            J += [(ds, di, t, 31, sc, (6, 101, 101), 10, CONFIRM, PD, dict(FINAL, _protected_only=True)) for t in range(100)]
        for sc in ('meta1', 'meta2', 'single+meta1', 'single+meta2'):
            J += [(ds, di, t, 31, sc, (6, 101, 101), 10, CONFIRM, PD, dict(FINAL)) for t in range(100)]
    return J


def budget(width):
    return int(FINAL['_bt_budget'] * 101 / width)


def jobs_full():
    J = []
    for di, (ds, w) in enumerate(FULL.items()):
        for sc in ('single', 'burst4', 'burst8', 'burst10', 'burst10_paper'):
            J += [(ds, di, t, 41, sc, (6, 101, w), 10, CONFIRM, PD, dict(FINAL, _protected_only=True, _bt_budget=budget(w))) for t in range(FULL_N[sc])]
    return J


def run(parts, workers, prefix='E_K_final'):
    jobs = []
    for name, J in parts:
        jobs += [(name, j) for j in J]
    cost = {'single': 0, 'k2': 1, 'k3': 1, 'k5': 2, 'meta1': 0, 'meta2': 0, 'single+meta1': 0, 'single+meta2': 0, 'burst4': 2,
            'burst8': 4, 'mburst2_L8': 5, 'mburst3_L8': 6, 'burst10_paper': 6, 'burst10': 7}
    jobs.sort(key=lambda nj: -(cost[nj[1][4]] * 1000 + nj[1][5][2]))        # heavy jobs first
    outs = {name: REPO / f'results/{prefix}_{name}' for name, _ in parts}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    rows = {name: [] for name, _ in parts}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(X.run_trial, j): name for name, j in jobs}
        for i, f in enumerate(as_completed(futs)):
            name = futs[f]
            try:
                rows[name].extend(f.result())
            except Exception as e:
                print('FAILED trial', name, repr(e)[:300], flush=True)
            if (i + 1) % 50 == 0:
                print(f'{i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
                for n, o in outs.items():
                    pd.DataFrame(rows[n]).to_csv(o / 'trials_partial.csv', index=False)
    for n, o in outs.items():
        df = pd.DataFrame(rows[n])
        df.to_csv(o / 'trials.csv', index=False)
        X.summarize(df).to_csv(o / 'summary.csv', index=False)
    print('done', {n: len(r) for n, r in rows.items()}, f'{time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--part', default='both', choices=['crop', 'full', 'both'])
    ap.add_argument('--record', default='24_8', choices=list(RECORDS))
    a = ap.parse_args()
    parts = []
    set_record(a.record)
    if a.part in ('crop', 'both'):
        parts.append(('crop', jobs_crop()))
    if a.part in ('full', 'both'):
        parts.append(('full', jobs_full()))
    run(parts, a.workers, PREFIX[a.record])


if __name__ == '__main__':
    main()
