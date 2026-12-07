"""Position features of the stream errors of a run (same columns as results/analysis/positions.csv of analyze_runs.py), computed
from the crop origins stored in the trials (no random-number reconstruction needed).

    python CEAS/tools/compute_positions.py E_K_final_crop   ->  results/analysis/positions_E_K_final_crop.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec, data, stream  # noqa: E402

RES = REPO / 'results'


def main(run, fname='trials.csv'):
    T = pd.read_csv(RES / run / fname)
    S = T[(T.protected_metadata == 1) & (T.n_stream_flips > 0) & (T.n_meta_flips == 0)]
    params = codec.CodecParams(omega=4, vmin=6, vmax=9, **({'crc_width': 24, 'crc_poly': 0x864CFB, 'ref_bits': 8} if 'final24' in run else {}))
    rows = []
    for ds, G in S.groupby('dataset'):
        scene, _ = data.load_scene(ds)
        for _, r in G.iterrows():
            z0, y0, x0 = int(r.crop_z0), int(r.crop_y0), int(r.crop_x0)
            cube = np.ascontiguousarray(scene[z0:z0 + int(r.nz), y0:y0 + int(r.ny), x0:x0 + int(r.nx)]).astype(np.int64)
            s = stream.encode(cube, params)
            assert s.nbits == int(r.stream_bits)
            fl = np.array([int(v) for v in str(r.stream_flips).split()])
            starts = [fl[0]] + [b for a, b in zip(fl[:-1], fl[1:]) if b - a > 10]
            gs = np.sort(np.searchsorted(s.row_start, starts, side='right') - 1)
            g = int(gs[0])
            off = (fl[0] - s.row_start[g]) / (s.row_start[g + 1] - s.row_start[g])
            rows.append((run, ds, r.scenario, int(r.trial), g, s.shape[0] * s.shape[1], off, s.ref_cols[g] / s.shape[2],
                         int(np.diff(gs).min()) if len(gs) > 1 else 999, int(fl[-1] - fl[0] + 1)))
    P = pd.DataFrame(rows, columns=['run', 'dataset', 'scenario', 'trial', 'g', 'ng', 'frac_in_row', 'ref_frac', 'min_row_dist', 'span'])
    P.to_csv(RES / 'analysis' / f'positions_{run}.csv', index=False)
    print(len(P), 'positions')


if __name__ == '__main__':
    main(sys.argv[1], *(sys.argv[2:3]))
