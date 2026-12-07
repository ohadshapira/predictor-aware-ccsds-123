"""Strength of the row check at EQUAL record length (40 bits with the 8-bit record check), final receiver, paired with the
final crop run (seed 31, same scene indices, so the same crops and errors as results/E_K_final_crop):

  16+16  CRC-16 + 16-bit reference sample (the record of the paper)        -> taken from E_K_final_crop
  32+0   CRC-32, no reference sample (no anchors: diagonal pass off)       -> results/E_L_check_32_0
  24+8   CRC-24 + low 8 bits of the reference sample (diagonal pass on)   -> results/E_L_check_24_8

    python CEAS/tools/run_checks.py [--workers 3]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'CEAS' / 'tools'))
from edac_v2 import codec as C, experiment as X  # noqa: E402
from run_final import ALL19, BENCH, FINAL, CONFIRM  # noqa: E402

VARIANTS = {'32_0': dict(crc_width=32, crc_poly=0x04C11DB7, ref_bits=0), '24_8': dict(crc_width=24, crc_poly=0x864CFB, ref_bits=8)}
SCEN = ('burst8', 'burst10', 'burst10_paper')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--trials', type=int, default=100)
    a = ap.parse_args()
    for name, kw in VARIANTS.items():
        params = C.CodecParams(P=3, omega=4, vmin=6, vmax=9, **kw)
        pd_ = {k: getattr(params, k) for k in params.__dataclass_fields__}
        rkw = dict(FINAL, _protected_only=True)
        if kw['ref_bits'] == 0:
            rkw['diag'] = False
        jobs = [(ds, ALL19.index(ds), t, 31, sc, (6, 101, 101), 10, CONFIRM, pd_, rkw) for sc in SCEN for ds in BENCH for t in range(a.trials)]
        out = REPO / f'results/E_L_check_{name}'
        out.mkdir(parents=True, exist_ok=True)
        rows, t0 = [], time.time()
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(X.run_trial, j) for j in jobs]
            for i, f in enumerate(as_completed(futs)):
                try:
                    rows.extend(f.result())
                except Exception as e:
                    print('FAILED trial', name, repr(e)[:300], flush=True)
                if (i + 1) % 100 == 0:
                    print(f'{name}: {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
                    pd.DataFrame(rows).to_csv(out / 'trials_partial.csv', index=False)
        pd.DataFrame(rows).to_csv(out / 'trials.csv', index=False)
        print(name, 'done', len(rows), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
