"""Final receiver: for every trial with protected records, a stream error and metadata errors that was not recovered exactly,
recover the SAME stream error once more with intact metadata. If that succeeds, the loss is due to the erased record.

    python CEAS/tools/check_meta_failures_final.py  ->  results/analysis/meta_failures_check_final.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'CEAS' / 'tools'))
from edac_v2 import backtrack, data, errors, metadata, stream  # noqa: E402
import run_final as R  # noqa: E402
from run_final import FINAL, CONFIRM  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else 'E_N_crop'
TWO_PASS = RUN.startswith('E_N')                  # the final run: receiver with the second pass
if not TWO_PASS:
    R.set_record('24_8' if 'final24' in RUN else '16_16')
import run_final2 as F2  # noqa: E402
PARAMS = F2.PARAMS if TWO_PASS else R.PARAMS
if TWO_PASS:
    FINAL, CONFIRM = F2.BASE, F2.CONFIRM
t = pd.read_csv(REPO / 'results' / RUN / 'trials.csv')
bad = t[(t.protected_metadata == 1) & t.scenario.str.startswith('single+') & (t.outcome != 'exact')]
kw = {k: v for k, v in FINAL.items() if not k.startswith('_')}
rows = []
for _, r in bad.iterrows():
    scene, _ = data.load_scene(r.dataset)
    cube = np.ascontiguousarray(scene[r.crop_z0:r.crop_z0 + r.nz, r.crop_y0:r.crop_y0 + r.ny, r.crop_x0:r.crop_x0 + r.nx]).astype(np.int64)
    s = stream.encode(cube, PARAMS)
    fl = np.array([int(float(v)) for v in str(r.stream_flips).split()])
    meta, _ = metadata.build(s, True)
    res = (backtrack.recover_two_pass if TWO_PASS else backtrack.recover_bt)(errors.apply(s.bits, fl), s.shape, PARAMS, meta, s.ref_cols, depth=FINAL['_backtrack'], confirm=CONFIRM,
                               bt_budget=FINAL['_bt_budget'], **kw)
    ok = bool(np.array_equal(res['bits'], s.bits))
    rows.append({'dataset': r.dataset, 'scenario': r.scenario, 'trial': int(r.trial), 'outcome_with_meta_errors': r.outcome,
                 'exact_with_clean_metadata': int(ok)})
pd.DataFrame(rows).to_csv(REPO / 'results/analysis' / f'meta_failures_check_{RUN}.csv', index=False)
print(len(rows), 'trials;', sum(x['exact_with_clean_metadata'] for x in rows), 'exact with clean metadata')
