"""Figs. 4 and 5 of the paper: what ONE flipped bit of the compressed stream does, and what the receiver finds (two examples).

Everything is produced with the codec, the 24+8 record and the final receiver of the paper (two confirmation rows, backtracking,
second pass; settings of run_final2.py); nothing is replayed from older code.

What it does
------------
1. Takes one random 6 x 81 x 81 crop of a scene and compresses it (protected metadata).
2. Searches (fixed seed) for two single-bit errors in the first two bands:
     * "desync": the entropy decoder loses synchronization (the parse after the failing row is misaligned)  -> panels (a), (b)
     * "sync"  : the decoder stays synchronized (the next row still validates), so that the diagonal pass can narrow the
                 suspect region                                                                              -> panels (c), (d)
3. For each error runs the final receiver and draws two panels of the band that contains the error:
     what the receiver finds, on the reconstruction from the corrupted stream: reference samples, last validated row, first failing row, first failing diagonal d*,
         suspect samples of the failing row, and the true first wrong sample (known from the experiment)
     absolute error of this reconstruction, with the numbers of wrong samples
4. Writes  latex/figures/Fig4.pdf (desynchronized), latex/figures/Fig5.pdf (synchronized)  and  latex/figures-src/data/fig45.json  (every number quoted in the text).

Usage:  python CEAS/tools/make_fig45.py [--scene indian_pines] [--crop-seed 11] [--search-seed 5]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'CEAS' / 'tools'))
import run_final2 as F  # noqa: E402
from edac_v2 import backtrack, codec as C, data, errors, metadata, recover as RV, stream  # noqa: E402

OUT_FIG = REPO / 'CEAS' / 'latex' / 'figures'
OUT_DATA = REPO / 'CEAS' / 'latex' / 'figures-src' / 'data'
NZ, NY, NX = 6, 81, 81                           # crop of the figures: 6 bands of 81 x 81 samples
# drawn at its printed size (0.82 of the 31 pc text width; the height keeps the earlier aspect ratio, so that the page
# layout does not change), so that the font sizes below are the printed sizes
FIG_W_CM = 0.82 * 31 * 12 / 72.27 * 2.54
PANEL_IN = 1.334                                 # height of a panel at the printed size (inches)
HALO = [patheffects.withStroke(linewidth=2.2, foreground='white')]   # keeps the markings visible on dark and light samples
ERR_MAX = None                                   # upper end of the colour scale of the error, set in main()

# colours of Fig. 3 of the paper: reference samples yellow with a gold outline, validated samples blue, potential
# errors (suspect samples) pink, failing items and the error red; every marking also differs in shape or line style
COL = dict(ref='#FFE9A8', ref_edge='#B8901A', ok='#2F80C9', suspect='#F4B6B2', fail='#C0392B', true='#C0392B')
from matplotlib import colors as mcolors  # noqa: E402
ERR_CMAP = mcolors.LinearSegmentedColormap.from_list('err', plt.get_cmap('gray')(np.linspace(0.25, 1.0, 256)))
ERR_CMAP.set_bad('black')                                                 # correct samples (absolute error 0)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7.5,
    'axes.titlesize': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.5,
    'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600,
})


# ------------------------------------------------------------------------------------------------ the experiment
class Trial:
    """One crop, its stream and its metadata."""

    def __init__(self, scene, crop_seed):
        self.params = F.PARAMS
        self.cube, self.origin = data.random_crop(np.random.default_rng(crop_seed), scene, NY, NX, NZ)
        self.stream = stream.encode(self.cube, self.params)
        self.meta, _ = metadata.build(self.stream, True)
        self.par = self.stream.par
        self.delta = np.zeros(self.cube.shape, np.int64)                  # mapped indices of the error-free stream
        C.entropy_decode(self.stream.bits, self.stream.nbits, self.par, self.delta, np.zeros(self.cube.size + 1, np.int64))

    def flip(self, bit):
        """Receive the stream with one flipped bit: returns (corrupted bits, receiver result, decoded cube)."""
        rx = errors.apply(self.stream.bits, np.array([bit]))
        kw = {k: v for k, v in F.BASE.items() if not k.startswith('_')}
        result = backtrack.recover_two_pass(rx, self.stream.shape, self.params, self.meta, self.stream.ref_cols, depth=F.BASE['_backtrack'],
                                            Lmax=10, confirm=F.CONFIRM, bt_budget=int(F.BASE['_bt_budget'] * 101 / NX), **kw)
        decoded, _, _ = stream.decode_full(rx, self.stream.shape, self.params)
        return rx, result, decoded

    def wrong_indices(self, rx):
        """(flat index of the first wrong mapped index, share of the samples from there to the end whose index is wrong)."""
        d1 = np.zeros(self.cube.shape, np.int64)
        n = C.entropy_decode(rx, rx.shape[0], self.par, d1, np.zeros(self.cube.size + 1, np.int64))
        wrong = (d1 != self.delta).ravel()
        wrong[n:] = True                                                   # samples that could not be decoded
        idx = np.nonzero(wrong)[0]
        if len(idx) == 0:
            return None, 0.0
        return int(idx[0]), float(wrong[idx[0]:].mean())

    def first_wrong_sample(self, rx):
        """(row of the cube, column) of the first sample whose mapped index differs from the transmitted one."""
        d1 = np.zeros(self.cube.shape, np.int64)
        n = C.entropy_decode(rx, rx.shape[0], self.par, d1, np.zeros(self.cube.size + 1, np.int64))
        wrong = np.nonzero((d1 != self.delta).ravel()[:n])[0]
        return (int(wrong[0]) // NX, int(wrong[0]) % NX) if len(wrong) else (None, None)


def anchors_of_diagonal_pass(trial, bit):
    """Repeats the recovery of one flipped bit and records, for the diagonal pass of the first failing row, every reference sample
    of the rows that the pass checks: (row in band, column, diagonal, matches its record). Wraps the receiver function; read-only."""
    log, orig = [], RV._diag_span

    def spy(bits, nbits, par, shape, g_s, g_fail, ran_out, p_lo, p_hi, ref_cols, mvalid, mtref, recon, dcen, *rest):
        out = orig(bits, nbits, par, shape, g_s, g_fail, ran_out, p_lo, p_hi, ref_cols, mvalid, mtref, recon, dcen, *rest)
        if out.get('ran'):
            nz, ny, nx = shape
            z = g_fail // ny
            delta, pos = np.zeros(shape, np.int64), np.zeros(nz * ny * nx + 1, np.int64)
            n = C.entropy_decode(bits, nbits, par, delta, pos)
            rc, dc = recon.copy(), dcen.copy()
            C.diag_band(z, delta, rc, dc, par)
            crcs = np.zeros(nz * ny, np.int64)
            C.row_crcs(delta, par, crcs)
            mcrc = rest[-1]
            g_end = g_fail + 1                                    # the same rows as the receiver checks
            while g_end < (z + 1) * ny and (g_end + 1) * nx <= n and mvalid[g_end] and int(crcs[g_end]) == int(mcrc[g_end]):
                g_end += 1
            rm = int(par[C.P_REFMASK])
            log.append((g_fail, out['d_star'], [(g - z * ny, int(ref_cols[g]), g - z * ny + int(ref_cols[g]),
                                                 (int(rc[z, g - z * ny, int(ref_cols[g])]) & rm) == int(mtref[g]))
                                                for g in range(z * ny, g_end) if mvalid[g]]))
        return out
    RV._diag_span = spy
    try:
        _, res, _ = trial.flip(bit)
    finally:
        RV._diag_span = orig
    info = res['diag'][0]
    return next(a for g, d, a in log if g == info['g_fail'] and d == info['d_star'])


def find_cases(trial, rng, max_tries=60000, rows=(35, 45), cols=(41, 59)):
    """Pick one 'desync' and one 'sync' error. The first wrong sample lies in the middle of its band
    (rows 35..45 and columns 41..59 of its band, i.e. in the middle) so that the damage below and after it is visible. Further criteria:
    desync: at least 90 % of the mapped indices after the error are wrong (the decoder never resynchronizes);
    sync  : the next row validates and the diagonal pass narrows the suspect region of the failing row, which then contains
            the first wrong sample; the suspect region has at most 61 columns; the band has 150..2000 wrong samples."""
    s = trial.stream
    found = {}
    for bit in rng.permutation(int(s.row_start[2 * NY]))[:max_tries]:       # errors in bands 0-1: later bands show the effect
        bit = int(bit)
        rx = errors.apply(s.bits, np.array([bit]))
        row, col = trial.first_wrong_sample(rx)
        if row is None or row >= 2 * NY or not rows[0] <= row % NY <= rows[1] or not cols[0] <= col <= cols[1]:
            continue
        rx, res, dec = trial.flip(bit)
        if not res['diag']:
            continue
        info = res['diag'][0]
        z = info['g_fail'] // NY
        wrong_band = int((dec[z] != trial.cube[z]).sum())
        kind = 'sync' if info['aligned'] else 'desync'
        if kind in found:
            continue
        first, share_wrong = trial.wrong_indices(rx)
        if kind == 'desync' and share_wrong >= 0.9 and wrong_band > 1500:
            found[kind] = (bit, rx, res, dec, wrong_band)
        elif kind == 'sync' and 150 < wrong_band < 2000 and info['applied'] and col <= info['c_max'] <= 60:
            found[kind] = (bit, rx, res, dec, wrong_band)
        if len(found) == 2:
            return found
    raise RuntimeError('no suitable error found: change --crop-seed / --search-seed')


# ------------------------------------------------------------------------------------------------ drawing
GRID = dict(left=0.10, right=0.865, wspace=0.42)                                         # layout at the printed size
LEGEND_AT = (0.5, 0.005)                                                                   # legend, in figure units


def axes_frame(ax, letter, title):
    ax.set_xlim(-0.5, NX - 0.5); ax.set_ylim(NY - 0.5, -0.5)
    ax.set_xticks(range(0, NX, 20)); ax.set_yticks(range(0, NY, 20))
    ax.set_xlabel('x (column)', labelpad=1.5); ax.set_ylabel('y (row)', labelpad=1.5)
    ax.set_title(f'({letter}) {title}', loc='left', pad=3, fontweight='bold', fontsize=7.5)


def draw_diagonals(ax, d_star, marks):
    """The first failing diagonal d*, drawn upward from its failing reference sample that is nearest to the first wrong sample (red,
    dashed; the sample is not marked, because it lies next to the first wrong sample), and, as in Fig. 3(c), the passing reference
    sample nearest to the first wrong sample below the failing row with its upper anti-diagonal (blue)."""
    ref_fail, ref_ok = marks
    r, c = ref_fail
    x_end = min(d_star, NX - 0.5)
    ax.plot([c, x_end], [r, d_star - x_end], c=COL['fail'], lw=0.9, ls=(0, (4, 2)), zorder=4, path_effects=HALO)
    if ref_ok is not None:
        r, c = ref_ok
        x_end = min(r + c, NX - 0.5)
        ax.plot([c, x_end], [r, r + c - x_end], c=COL['ok'], lw=1.1, zorder=4, path_effects=HALO)
        ax.scatter([c], [r], s=16, marker='s', c=COL['ref'], edgecolors=COL['ok'], linewidths=1.1, zorder=6)


def draw_wrong(ax, rc):
    ax.scatter([rc[1]], [rc[0]], marker='x', s=34, c='black', linewidths=1.5, zorder=8, path_effects=HALO)   # over the reference samples


def draw_findings(ax, trial, res, z, wrong_rc, marks):
    """Panels (a), (c): what the receiver finds in the band z, drawn over the image decoded from the corrupted stream."""
    info = res['diag'][0]
    y_fail = info['g_fail'] - z * NY
    refs = trial.stream.ref_cols[z * NY:(z + 1) * NY]
    if y_fail > 0:
        ax.plot([1.0, 1.0], [-0.5, y_fail - 0.5], c=COL['ok'], lw=3.0, solid_capstyle='butt', zorder=4, path_effects=HALO)
    # the suspect samples of the failing row (drawn three rows high, so that they are visible at the printed size)
    ax.add_patch(Rectangle((-0.5, y_fail - 1.5), info['S_cols'], 3.0, fc=COL['suspect'], ec=COL['fail'], lw=0.6, zorder=3))
    ax.axhline(y_fail, c=COL['fail'], lw=1.0, zorder=4)
    ax.scatter(refs, np.arange(NY), s=4.5, marker='s', c=COL['ref'], edgecolors=COL['ref_edge'], linewidths=0.35, zorder=5)
    if info['d_star'] is not None:
        draw_diagonals(ax, info['d_star'], marks)
    if wrong_rc is not None:
        draw_wrong(ax, wrong_rc)


def legend_handles(synchronized):
    """The legend of one figure; the diagonals and the passing reference sample only for the synchronized example."""
    h = [Line2D([], [], marker='s', ls='', ms=3.4, mfc=COL['ref'], mec=COL['ref_edge'], mew=0.45, label='Reference samples'),
            Line2D([], [], c=COL['ok'], lw=3.0, solid_capstyle='butt', label='Validated rows'),
            Line2D([], [], c=COL['fail'], lw=1.0, label='First failing row'),
            Patch(fc=COL['suspect'], ec=COL['fail'], lw=0.6, label='Suspect samples of the failing row'),
            Line2D([], [], marker='x', ls='', ms=5, mec='black', mew=1.5, label='First wrong sample'),
            Line2D([], [], c=COL['fail'], lw=0.9, ls=(0, (4, 2)), label='First failing diagonal $d^*$'),
            Line2D([], [], marker='s', ls='', ms=4.2, mfc=COL['ref'], mec=COL['ok'], mew=1.1, label='Passing reference sample'),
            Line2D([], [], c=COL['ok'], lw=1.1, label='Its upper anti-diagonal')]
    return h if synchronized else h[:5]


def render(case, axes, letters, trial):
    """Two panels of one example: the findings of the receiver and the absolute error."""
    bit, rx, res, decoded, wrong_band = case
    info = res['diag'][0]
    g = info['g_fail']
    z = g // NY
    y_fail = g - z * NY
    ref_ok = ref_fail = None
    if info['d_star'] is not None:
        anchors = anchors_of_diagonal_pass(trial, bit)
        assert all(ok for _, _, d, ok in anchors if d < info['d_star'])            # d* is the first diagonal with a mismatch
    orig = trial.cube[z].astype(float)
    shown = np.clip(decoded[z].astype(float), orig.min(), orig.max())          # display clipping (decoder overflow values)
    err = np.abs(shown - orig)
    true_row_col = trial.first_wrong_sample(rx)
    wrong_rc = (true_row_col[0] - z * NY, true_row_col[1]) if true_row_col[0] is not None and z * NY <= true_row_col[0] < (z + 1) * NY else None
    if info['aligned']:                       # decoder synchronized: the damage stays in the samples that depend on the first wrong one
        rr, cc = np.nonzero(decoded[z] != trial.cube[z])
        assert (rr >= wrong_rc[0]).all() and (rr + cc >= sum(wrong_rc)).all()
    if info['d_star'] is not None:            # passing reference sample below the failing row that is nearest to the first wrong sample
        below = [(r, c) for r, c, d, ok in anchors if ok and r > y_fail and d < info['d_star']]
        ref_ok = min(below, key=lambda rc: (rc[0] - wrong_rc[0]) ** 2 + (rc[1] - wrong_rc[1]) ** 2)
        assert sum(ref_ok) - y_fail < wrong_rc[1]                                  # its anti-diagonal crosses the failing row before the error
        on_d = [(r, c) for r, c, d, ok in anchors if not ok and d == info['d_star']]  # failing reference samples on d*
        ref_fail = min(on_d, key=lambda rc: (rc[0] - wrong_rc[0]) ** 2 + (rc[1] - wrong_rc[1]) ** 2)
        assert ref_fail[0] <= wrong_rc[0]                                          # d* drawn from it covers the first wrong sample's row
    cref = int(trial.stream.ref_cols[g])
    ref_fails = None
    if info['d_star'] is not None:            # the reference sample of the failing row and the bound of Steps 1 and 2 (Section 3.8)
        ref_fails = not next(ok for r, c, d, ok in anchors if r == y_fail)
        if ref_fails:
            assert info['S_cols'] - 1 == cref == info['d_star'] - y_fail and tuple(ref_fail) == (y_fail, cref)   # d* drawn from this sample
    wrong_total = int((decoded != trial.cube).sum())
    exact = bool(np.array_equal(res['bits'], trial.stream.bits))
    assert exact

    for a, letter, title in zip(axes, letters, ['Findings of the receiver', 'Absolute error']):
        axes_frame(a, letter, title)
    axes[0].imshow(shown, cmap='gray', interpolation='nearest', vmin=orig.min(), vmax=orig.max(), aspect='equal')
    draw_findings(axes[0], trial, res, z, wrong_rc, (ref_fail, ref_ok))
    im = axes[1].imshow(np.ma.masked_equal(err, 0), cmap=ERR_CMAP, interpolation='nearest', aspect='equal',
                        norm=mcolors.LogNorm(vmin=1, vmax=ERR_MAX))
    if info['aligned'] and info['d_star'] is not None:                          # (d): the same diagonals over the error
        draw_diagonals(axes[1], info['d_star'], (ref_fail, ref_ok))
        draw_wrong(axes[1], wrong_rc)
    row_bits = int(trial.stream.row_start[g + 1] - trial.stream.row_start[g])
    axes[1].text(0.5, 0.96, f'{wrong_band:,} wrong samples\n({wrong_total:,} in 6 bands)\n'
                            f'Flipped bit {bit - int(trial.stream.row_start[g])}\nof {row_bits} in row {g - z * NY}',
                 transform=axes[1].transAxes, ha='center', va='top', fontsize=7.0,
                 bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.35', lw=0.4, alpha=0.93), zorder=7)
    cax = axes[1].inset_axes([1.035, 0.0, 0.045, 1.0])
    cb = axes[1].figure.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7, width=0.4, length=2); cb.outline.set_linewidth(0.4)
    cb.set_label('Absolute error (log scale)', fontsize=7.5, labelpad=2)
    return {'band': z, 'row_of_cube': g, 'row_in_band': g - z * NY, 'row_bits': row_bits,
            'bit_in_row': bit - int(trial.stream.row_start[g]), 'aligned_after_failing_row': bool(info['aligned']),
            'reference_column_of_failing_row': cref, 'reference_sample_of_failing_row_fails': ref_fails,
            'first_failing_diagonal': info['d_star'],
            'failing_reference': None if ref_fail is None else {'row': int(ref_fail[0]), 'col': int(ref_fail[1]), 'diagonal': int(sum(ref_fail))},
            'passing_reference': None if ref_ok is None else {'row': int(ref_ok[0]), 'col': int(ref_ok[1]), 'diagonal': int(sum(ref_ok))},
            'first_wrong_diagonal': None if wrong_rc is None else int(sum(wrong_rc)), 'span_narrowed': bool(info['applied']), 'suspect_columns': info['S_cols'],
            'first_wrong_sample': {'row': true_row_col[0], 'col': true_row_col[1]},
            'wrong_samples_band': wrong_band, 'wrong_samples_total': wrong_total, 'restored_bit_exact': exact,
            'hypotheses_tested': int(res['tested']), 'status': res['status']}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scene', default='indian_pines')
    ap.add_argument('--crop-seed', type=int, default=11)
    ap.add_argument('--search-seed', type=int, default=5)
    a = ap.parse_args()
    trial = Trial(a.scene, a.crop_seed)
    cases = find_cases(trial, np.random.default_rng(a.search_seed))
    global ERR_MAX                                                     # one colour scale for (b) and (d)
    ERR_MAX = max(float(np.abs(np.clip(c[3][c[2]['diag'][0]['g_fail'] // NY].astype(float), trial.cube[c[2]['diag'][0]['g_fail'] // NY].min(),
                                       trial.cube[c[2]['diag'][0]['g_fail'] // NY].max()) - trial.cube[c[2]['diag'][0]['g_fail'] // NY]).max())
                  for c in cases.values())
    OUT_FIG.mkdir(parents=True, exist_ok=True); OUT_DATA.mkdir(parents=True, exist_ok=True)
    info = {'scene': a.scene, 'crop_origin_zyx': [int(v) for v in trial.origin], 'crop_shape_zyx': [NZ, NY, NX]}
    for key, name in (('desync', 'Fig4.pdf'), ('sync', 'Fig5.pdf')):         # one figure per example
        handles = legend_handles(key == 'sync')
        rows = (len(handles) + 1) // 2
        top_in, axis_in, legend_in = 0.22, 0.36, rows * 0.135 + 0.08
        h_in = top_in + PANEL_IN + axis_in + legend_in
        fig = plt.figure(figsize=(FIG_W_CM / 2.54, h_in))
        gs = fig.add_gridspec(1, 2, left=GRID['left'], right=GRID['right'], wspace=GRID['wspace'],
                              top=1 - top_in / h_in, bottom=(axis_in + legend_in) / h_in)
        info[key] = render(cases[key], [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])], 'ab', trial)
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=LEGEND_AT, ncol=2, fontsize=7.0, frameon=False,
                   handlelength=1.8, columnspacing=1.0, handletextpad=0.5, labelspacing=0.45)
        fig.savefig(OUT_FIG / name, format='pdf')
        plt.close(fig)
    (OUT_DATA / 'fig45.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
