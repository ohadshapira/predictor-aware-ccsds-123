"""Analysis of results/E_X_diagscale_<part>/trials.csv (see exp_diag_scaling.py).

Per crop shape and anchor stride: share of trials in which the span was narrowed, hypotheses saved by the diagonal pass (paired:
same trial, same stride, pass on vs off), span left after narrowing, slack of the bound (c_max minus the column of the first
wrong sample), and outcome changes. 95 % intervals by a bootstrap over trials (the trial is the unit: crop + error).

    python CEAS/tools/analyze_diag_scaling.py single|burst10
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
B = 2000


def paired(df):
    k = ['scene', 'trial', 'ny', 'nx', 'stride']
    on = df[df.diag == 1].set_index(k)
    off = df[df.diag == 0].set_index(k)[['hyp', 'exact', 'outcome']]
    m = on.join(off, rsuffix='_off').reset_index()
    m['tid'] = m.scene + ':' + m.trial.astype(str) + ':' + m.ny.astype(str) + 'x' + m.nx.astype(str)
    return m


def red(g):
    return 1 - g.hyp.sum() / g.hyp_off.sum()


def sums(g):
    x = g.groupby('tid')[['hyp', 'hyp_off']].sum()
    return x.index.values, x.hyp.values.astype(float), x.hyp_off.values.astype(float)


def boot(g, f, rng):
    _, on, off = sums(g)
    n = len(on)
    pick = rng.integers(0, n, (B, n))
    vals = 1 - on[pick].sum(1) / off[pick].sum(1)
    return np.percentile(vals, [2.5, 97.5])


def table(m, rng):
    out = []
    for (ny, nx, s), g in m.groupby(['ny', 'nx', 'stride']):
        nar = g[g.applied == True]  # noqa: E712
        lo, hi = boot(g, red, rng)
        ok = nar[(nar.fw_row >= 0) & (nar.r_fail == nar.fw_row)]
        out.append({'ny': ny, 'nx': nx, 'stride': s, 'n': len(g), 'aligned%': 100 * g.aligned.mean(),
                    'narrowed%': 100 * g.applied.mean(), 'saved%': 100 * red(g), 'saved_ci': f'[{100*lo:.1f},{100*hi:.1f}]',
                    'saved%_narrowed': 100 * red(nar) if len(nar) else np.nan,
                    'span_left%': 100 * (nar.span_narrow / nar.span_full).mean() if len(nar) else np.nan,
                    'cols_left%': 100 * ((nar.c_max + 1) / nar.nx).mean() if len(nar) else np.nan,
                    'first_wrong_col%': 100 * ((ok.fw_col + 1) / ok.nx).mean() if len(ok) else np.nan,
                    'slack_cols': (ok.c_max - ok.fw_col).mean() if len(ok) else np.nan,
                    'slack%': 100 * ((ok.c_max - ok.fw_col) / ok.nx).mean() if len(ok) else np.nan,
                    'loc_ok%': 100 * nar.loc_ok.mean() if len(nar) else np.nan,
                    'fallback': int(g.fallback.fillna(False).astype(bool).sum()),
                    'outcome_diff': int((g.outcome != g.outcome_off).sum()), 'exact%': 100 * g.exact.mean()})
    return pd.DataFrame(out)


def contrast(m, rng, sel_a, sel_b, label):
    """Difference of the saving between two selections: paired by trial if they contain the same trials (strides), else
    unpaired (shapes)."""
    a, b = m[sel_a], m[sel_b]
    d = 100 * (red(b) - red(a))
    ia, ona, offa = sums(a)
    ib, onb, offb = sums(b)
    if set(ia) == set(ib):
        order = pd.Index(ib).get_indexer(ia)
        onb, offb = onb[order], offb[order]
        pa = rng.integers(0, len(ia), (B, len(ia))); pb = pa
        kind = 'paired'
    else:
        pa = rng.integers(0, len(ia), (B, len(ia))); pb = rng.integers(0, len(ib), (B, len(ib)))
        kind = 'unpaired'
    vals = 100 * ((1 - onb[pb].sum(1) / offb[pb].sum(1)) - (1 - ona[pa].sum(1) / offa[pa].sum(1)))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    print(f'  {label}: {d:+.1f} points  95% CI [{lo:+.1f}, {hi:+.1f}]  ({kind})')


def main(part):
    df = pd.read_csv(REPO / 'results' / f'E_X_diagscale_{part}' / 'trials.csv')
    m = paired(df)
    rng = np.random.default_rng(0)
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
    t = table(m, rng)
    t.to_csv(REPO / 'results' / f'E_X_diagscale_{part}' / 'summary.csv', index=False)
    print(t.to_string(index=False, float_format=lambda v: f'{v:.1f}'))
    print('\nby shape (all strides pooled):')
    for (ny, nx), g in m.groupby(['ny', 'nx']):
        print(f'  {ny}x{nx}: saved {100*red(g):.1f} %, narrowed {100*g.applied.mean():.1f} %')
    print('\nby stride (all shapes pooled):')
    for s, g in m.groupby('stride'):
        print(f'  stride {s}: saved {100*red(g):.1f} %, narrowed {100*g.applied.mean():.1f} %')
    print('\ncontrasts of the saving (b minus a):')
    sq = m[m.ny == m.nx]
    for n in sorted(sq.nx.unique()):
        if n != 101:
            contrast(m, rng, (m.ny == 101) & (m.nx == 101) & (m.stride == 10), (m.ny == n) & (m.nx == n) & (m.stride == 10),
                     f'{n}x{n} vs 101x101, stride 10')
    for ny, nx in sorted({(a, b) for a, b in zip(m.ny, m.nx) if a != b}):
        contrast(m, rng, (m.ny == 101) & (m.nx == 101) & (m.stride == 10), (m.ny == ny) & (m.nx == nx) & (m.stride == 10),
                 f'{ny}x{nx} vs 101x101, stride 10')
    for s in sorted(m.stride.unique()):
        if s != 10:
            contrast(m, rng, m.stride == 10, m.stride == s, f'stride {s} vs 10, all shapes')
    for n in sorted(sq.nx.unique()):
        for s in sorted(m.stride.unique()):
            if s > 10:
                contrast(m, rng, (m.ny == n) & (m.nx == n) & (m.stride == 10), (m.ny == n) & (m.nx == n) & (m.stride == s),
                         f'{n}x{n}: stride {s} vs 10')


if __name__ == '__main__':
    main(sys.argv[1])
