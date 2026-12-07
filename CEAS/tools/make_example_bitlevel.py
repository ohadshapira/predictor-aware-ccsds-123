"""Real example for the bit-level correction paragraph of Section 2.5 (Indian Pines, crop of 6 x 101 x 101, protected metadata).

Searches seeds for a burst of seven bits in row r=10 of the last band, in which five bits are flipped, with the receiver of
Section 2 (row-major + diagonal pass, no Step 6 needed), and prints the numbers quoted in the text.

    python CEAS/tools/make_example_bitlevel.py
"""
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, data, metadata, recover, stream  # noqa: E402

params = C.CodecParams(omega=4, vmin=6, vmax=9, crc_width=24, crc_poly=0x864CFB, ref_bits=8)   # record of the final paper
found = 0
for seed in range(1, 400):
    rng = np.random.default_rng(np.random.SeedSequence([77, seed]))
    cube, org = data.random_crop(rng, 'indian_pines', 101, 101, 6)
    s = stream.encode(cube, params)
    g = 5 * 101 + 10
    a, b = int(s.row_start[g]), int(s.row_start[g + 1])
    if b - a < 60:
        continue
    p0 = a + int(rng.integers(5, (b - a) // 2))        # start of the 7-bit window, inside the row
    inner = rng.choice(np.arange(1, 6), size=3, replace=False)
    flips = sorted([p0, p0 + 6] + [p0 + int(i) for i in inner])      # first and last bit of the burst + three interior bits
    rx = s.bits.copy()
    for f in flips:
        rx[f] ^= 1
    meta, _ = metadata.build(s, True)
    t0 = time.time()
    r = recover.recover(rx, s.shape, params, meta, s.ref_cols, confirm=2)   # final receiver: two confirmation rows
    dt = time.time() - t0
    exact = bool(np.array_equal(r['bits'], s.bits))
    ev = r['events'][0] if r['events'] else None
    dg = r['diag'][0] if r.get('diag') else None
    print(f"seed {seed}: row {g} ({b - a} bits) first flipped bit {flips[0] - a} window offsets {[f - p0 for f in flips]} -> exact={exact} "
          f"hypotheses={r['tested']} t={dt:.2f}s n_pass={ev['n_pass'] if ev else None} status={r['status']}")
    if dg:
        print('   diag:', {k: dg[k] for k in ('g_fail', 'applied', 'aligned', 'S_cols', 'span_full', 'span_narrow', 'fallback') if k in dg})
    if exact:
        found += 1
        if found >= 6:
            break
