"""Fig. 3 of the paper: what ONE flipped bit of the compressed stream does, and what the receiver finds (two examples).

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
4. Writes  latex/figures/Fig3.pdf  and  latex/figures-src/data/fig45.json  (every number quoted in the text).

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
from edac_v2 import backtrack, codec as C, data, errors, metadata, stream  # noqa: E402

OUT_FIG = REPO / 'CEAS' / 'latex' / 'figures'
OUT_DATA = REPO / 'CEAS' / 'latex' / 'figures-src' / 'data'
NZ, NY, NX = 6, 81, 81                           # crop of the figures: 6 bands of 81 x 81 samples
# drawn at its printed size (0.82 of the 31 pc text width; the height keeps the earlier aspect ratio, so that the page
# layout does not change), so that the font sizes below are the printed sizes
FIG_W_CM = 0.82 * 31 * 12 / 72.27 * 2.54
FIG_H_CM = FIG_W_CM * 13.4 / 11.6
HALO = [patheffects.withStroke(linewidth=2.2, foreground='white')]   # keeps the markings visible on dark and light samples

# colours: colour-blind-safe set (Okabe-Ito); every marking also differs in shape / line style
COL = dict(ref='#E69F00', ok='#009E73', fail='#0072B2', diag='#CC79A7', suspect='#D55E00', true='#D55E00')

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
GRID = dict(left=0.10, right=0.865, bottom=0.15, top=0.965, wspace=0.42, hspace=0.48)   # layout at the printed size
LEGEND_AT = (-0.22, -0.20)                                                                 # legend, in axes units of the left panel


def axes_frame(ax, letter, title):
    ax.set_xlim(-0.5, NX - 0.5); ax.set_ylim(NY - 0.5, -0.5)
    ax.set_xticks(range(0, NX, 20)); ax.set_yticks(range(0, NY, 20))
    ax.set_xlabel('x (column)', labelpad=1.5); ax.set_ylabel('y (row)', labelpad=1.5)
    ax.set_title(f'({letter}) {title}', loc='left', pad=3, fontweight='bold', fontsize=7.5)


def draw_findings(ax, trial, res, z, true_row_col):
    """Panel (b): the output of the receiver for the band z."""
    info = res['diag'][0]
    g = info['g_fail']
    y_fail = g - z * NY
    refs = trial.stream.ref_cols[z * NY:(z + 1) * NY]
    ax.scatter(refs, np.arange(NY), s=6, c=COL['ref'], edgecolors='white', linewidths=0.3, zorder=3)
    handles = [Line2D([], [], marker='o', ls='', ms=3.6, mfc=COL['ref'], mec='white', mew=0.3, label='Reference samples')]
    if y_fail > 0:
        ax.plot([1.0, 1.0], [-0.5, y_fail - 0.5], c=COL['ok'], lw=3.0, solid_capstyle='butt', zorder=4, path_effects=HALO)
        handles.append(Line2D([], [], c=COL['ok'], lw=3.0, solid_capstyle='butt', label=f'Validated rows (0\u2013{y_fail - 1})'))
    ax.axhline(y_fail, c=COL['fail'], lw=1.2, zorder=4, path_effects=HALO)
    handles.append(Line2D([], [], c=COL['fail'], lw=1.2, label=f'First failing row ({y_fail})'))
    if info['d_star'] is not None:
        d = info['d_star']
        ax.plot([d, 0], [0, d], c=COL['diag'], lw=1.1, ls=(0, (5, 2)), zorder=4, path_effects=HALO)
        handles.append(Line2D([], [], c=COL['diag'], lw=1.1, ls=(0, (5, 2)), label=f'First failing diagonal ($d^*$ = {d})'))
    if info['applied']:
        ax.add_patch(Rectangle((-0.5, y_fail - 2.0), info['c_max'] + 1.0, 4.0, fill=False, ec=COL['suspect'], lw=1.1, zorder=5,
                               path_effects=HALO))
        handles.append(Patch(fc='none', ec=COL['suspect'], lw=1.1, label=f'Suspect samples (columns 0\u2013{info["c_max"]})'))
    if true_row_col[0] is not None and z * NY <= true_row_col[0] < (z + 1) * NY:
        ax.scatter([true_row_col[1]], [true_row_col[0] - z * NY], marker='x', s=30, c=COL['true'], linewidths=1.4, zorder=6,
                   path_effects=HALO)
        handles.append(Line2D([], [], marker='x', ls='', ms=5, mec=COL['true'], mew=1.4, label='First wrong sample'))
    return handles


def render(case, axes, letters, trial):
    """Two panels of one example: the findings of the receiver and the absolute error."""
    bit, rx, res, decoded, wrong_band = case
    info = res['diag'][0]
    g = info['g_fail']
    z = g // NY
    orig = trial.cube[z].astype(float)
    shown = np.clip(decoded[z].astype(float), orig.min(), orig.max())          # display clipping (decoder overflow values)
    err = np.abs(shown - orig)
    true_row_col = trial.first_wrong_sample(rx)
    wrong_total = int((decoded != trial.cube).sum())
    exact = bool(np.array_equal(res['bits'], trial.stream.bits))
    assert exact

    for a, letter, title in zip(axes, letters, ['Findings of the receiver', 'Absolute error']):
        axes_frame(a, letter, title)
    axes[0].imshow(shown, cmap='gray', interpolation='nearest', vmin=orig.min(), vmax=orig.max(), aspect='equal')
    handles = draw_findings(axes[0], trial, res, z, true_row_col)
    im = axes[1].imshow(err, cmap='gray', interpolation='nearest', aspect='equal', vmin=0, vmax=float(err.max()))
    row_bits = int(trial.stream.row_start[g + 1] - trial.stream.row_start[g])
    axes[1].text(0.5, 0.96, f'{wrong_band:,} wrong samples\nin this band\n({wrong_total:,} in the 6 bands)\n'
                            f'Flipped bit: {bit - int(trial.stream.row_start[g])} of\nrow {g} ({row_bits} bits)',
                 transform=axes[1].transAxes, ha='center', va='top', fontsize=7.0,
                 bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.35', lw=0.4, alpha=0.93), zorder=7)
    cax = axes[1].inset_axes([1.035, 0.0, 0.045, 1.0])
    cb = axes[1].figure.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7, width=0.4, length=2); cb.outline.set_linewidth(0.4)
    cb.set_label('Absolute error', fontsize=7.5, labelpad=2)
    axes[0].legend(handles=handles, loc='upper left', bbox_to_anchor=LEGEND_AT, ncol=2, fontsize=7.5, frameon=False,
                   handlelength=1.8, columnspacing=1.2, handletextpad=0.5, labelspacing=0.3)
    return {'band': z, 'row_of_cube': g, 'row_in_band': g - z * NY, 'row_bits': row_bits,
            'bit_in_row': bit - int(trial.stream.row_start[g]), 'aligned_after_failing_row': bool(info['aligned']),
            'first_failing_diagonal': info['d_star'], 'span_narrowed': bool(info['applied']), 'suspect_columns': info['S_cols'],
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
    OUT_FIG.mkdir(parents=True, exist_ok=True); OUT_DATA.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(FIG_W_CM / 2.54, FIG_H_CM / 2.54))
    gs = fig.add_gridspec(2, 2, left=GRID['left'], right=GRID['right'], bottom=GRID['bottom'], top=GRID['top'],
                          wspace=GRID['wspace'], hspace=GRID['hspace'])
    info = {'scene': a.scene, 'crop_origin_zyx': [int(v) for v in trial.origin], 'crop_shape_zyx': [NZ, NY, NX],
            'desync': render(cases['desync'], [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])], 'ab', trial),
            'sync': render(cases['sync'], [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])], 'cd', trial)}
    fig.savefig(OUT_FIG / 'Fig3.pdf', format='pdf')
    plt.close(fig)
    (OUT_DATA / 'fig45.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
