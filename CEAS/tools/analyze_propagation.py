"""How far does ONE random bit flip in the compressed stream reach? (reviewer 2, comment on Fig. 3b)

For every flip we compare, with the unmodified stream,
  * the entropy-decoded mapped indices (what the entropy decoder delivers, before any prediction), and
  * the reconstructed samples,
and classify the flip by the ROLE of the flipped bit in its codeword (unary zero, terminating one, remainder bits, raw first
sample, escape payload).

    python CEAS/tools/analyze_propagation.py [--per-scene 300] -> results/analysis/propagation.csv, propagation_summary.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from edac_v2 import codec as C, data, stream  # noqa: E402
from edac_v2.experiment import wilson  # noqa: E402

ROLES = {0: 'unary zero', 1: 'terminating one', 2: 'remainder (fixed-length)', 3: 'raw first sample', 4: 'escape payload'}


@njit(cache=True)
def roles(bits, nbits, PAR):
    """Role of every bit of the (error-free) stream: 0 unary zero, 1 terminating one, 2 remainder, 3 raw first sample, 4 escape."""
    NZ = PAR[C.P_NZ]; NY = PAR[C.P_NY]; NX = PAR[C.P_NX]
    D = PAR[C.P_D]; g0 = PAR[C.P_G0]; gs = PAR[C.P_GS]; kpp = PAR[C.P_KPP]; umax = PAR[C.P_UMAX]
    role = np.zeros(nbits, np.int8)
    p = 0
    sigma_acc = 0
    gamma = 0
    for z in range(NZ):
        for y in range(NY):
            for x in range(NX):
                t = y * NX + x
                if t == 0:
                    gamma = 1 << g0
                    sigma_acc = ((3 * (1 << (kpp + 6)) - 49) * gamma) >> 7
                    d = 0
                    for i in range(D):
                        role[p] = 3
                        d = (d << 1) | bits[p]
                        p += 1
                else:
                    thr = sigma_acc + ((49 * gamma) >> 7)
                    k = 0
                    if 2 * gamma <= thr:
                        for kk in range(1, D - 1):
                            if (gamma << kk) <= thr:
                                k = kk
                            else:
                                break
                    u = 0
                    escaped = False
                    while True:
                        if u == umax:
                            escaped = True
                            break
                        b = bits[p]
                        if b == 1:
                            role[p] = 1
                            p += 1
                            break
                        role[p] = 0
                        p += 1
                        u += 1
                    nread = D if escaped else k
                    low = 0
                    for i in range(nread):
                        role[p] = 4 if escaped else 2
                        low = (low << 1) | bits[p]
                        p += 1
                    d = low if escaped else ((u << k) | low)
                    if gamma < (1 << gs) - 1:
                        sigma_acc += d
                        gamma += 1
                    else:
                        sigma_acc = (sigma_acc + d + 1) >> 1
                        gamma = (gamma + 1) >> 1
    return role


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-scene', type=int, default=300)
    ap.add_argument('--seed', type=int, default=21)
    a = ap.parse_args()
    params = C.CodecParams(omega=4, vmin=6, vmax=9)
    rows = []
    for si, ds in enumerate(data.available()):
        rng = np.random.default_rng(np.random.SeedSequence([a.seed, si]))
        cube, _ = data.random_crop(rng, ds, 101, 101, 6)
        s = stream.encode(cube, params)
        nz, ny, nx = s.shape
        par = s.par
        n = cube.size
        d0 = np.zeros(s.shape, np.int64); pos0 = np.zeros(n + 1, np.int64)
        C.entropy_decode(s.bits, s.nbits, par, d0, pos0)
        role = roles(s.bits, s.nbits, par)
        for k in range(a.per_scene):
            p = int(rng.integers(0, s.nbits))
            rx = s.bits.copy(); rx[p] ^= 1
            d1 = np.zeros(s.shape, np.int64); pos1 = np.zeros(n + 1, np.int64)
            cnt = C.entropy_decode(rx, rx.shape[0], par, d1, pos1)
            dw = (d1 != d0).ravel()
            dw[cnt:] = True                                   # samples that could not be decoded count as wrong
            idx = np.nonzero(dw)[0]
            rec, _, _ = stream.decode_full(rx, s.shape, params)
            rw = (rec != cube).reshape(nz * ny, nx).any(axis=1)
            if len(idx) == 0:
                continue
            first = int(idx[0]); g1 = first // nx
            drow = np.zeros(nz * ny, bool); drow[np.unique(idx // nx)] = True
            rows_d = np.nonzero(drow)[0]
            rows.append({
                'scene': ds, 'bit': p, 'role': ROLES[int(role[p])], 'first_row': g1, 'first_col': first % nx,
                'n_wrong_indices': int(len(idx)), 'share_wrong_indices_%': 100.0 * len(idx) / n,
                'indices_wrong_in_next_row': bool(drow[g1 + 1]) if g1 + 1 < nz * ny else False,
                'indices_wrong_after_row_%d' % 5: bool(rows_d[-1] >= g1 + 5),
                'rows_with_wrong_indices': int(len(rows_d)), 'last_wrong_row_offset': int(rows_d[-1] - g1),
                'stream_resynchronised': bool(cnt == n and idx[-1] < n - 1) or bool(cnt == n and len(idx) < n - first),
                'samples_wrong_next_row': bool(rw[g1 + 1]) if g1 + 1 < nz * ny else False,
                'rows_with_wrong_samples': int(rw.sum()),
                'only_one_index_wrong': bool(len(idx) == 1),
            })
    df = pd.DataFrame(rows)
    out = REPO / 'results' / 'analysis'
    out.mkdir(exist_ok=True, parents=True)
    df.to_csv(out / 'propagation.csv', index=False)
    n = len(df)

    def ci(k, m):
        lo, hi = wilson(k, m)
        return f'{100 * k / m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]'

    lines = [f'{n} random single bit flips, {df.scene.nunique()} scenes (6 x 101 x 101 crops)\n']
    lines.append('Share of the stream bits by role (all scenes): ' + ', '.join(
        f'{r}: {100 * (df.role == r).mean():.1f} %' for r in ROLES.values()) + '  (as hit by the flips)\n')
    t = []
    for r in list(ROLES.values()) + ['ALL']:
        g = df if r == 'ALL' else df[df.role == r]
        if len(g) == 0:
            continue
        m = len(g)
        t.append({'bit role': r, 'flips': m, 'only one index wrong %': ci(int(g.only_one_index_wrong.sum()), m),
                  'indices wrong in the NEXT row %': ci(int(g.indices_wrong_in_next_row.sum()), m),
                  'indices still wrong >=5 rows later %': ci(int(g['indices_wrong_after_row_5'].sum()), m),
                  'samples wrong in the next row %': ci(int(g.samples_wrong_next_row.sum()), m),
                  'median wrong indices': int(g.n_wrong_indices.median()),
                  'median share of stream wrong %': round(g['share_wrong_indices_%'].median(), 2)})
    summ = pd.DataFrame(t)
    lines.append(summ.to_markdown(index=False))
    (out / 'propagation_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    print('\nwrong-index count quantiles (all flips):', df.n_wrong_indices.quantile([.1, .25, .5, .75, .9, .99]).round(0).tolist())
    print('rows with wrong samples (all flips) quantiles:', df.rows_with_wrong_samples.quantile([.1, .25, .5, .75, .9]).tolist())


if __name__ == '__main__':
    main()
