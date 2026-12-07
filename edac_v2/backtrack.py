"""Backtracking for the receiver of recover.py.

recover.py applies the first admissible hypothesis of a failing row. A wrong flip pattern that satisfies the checks of the
window by chance (and, with a probability that grows with the number of hypotheses tested, also the confirmation row) is then
accepted, the true error stays in the stream, and the receiver stops at a later row ("unrecovered"). Backtracking uses the
information the receiver already has at that point: when the stream cannot be continued, the last correction is withdrawn and
the next admissible hypothesis of the same window is tried (in the order of the search: increasing length, start position,
pattern), after which the receiver continues from there. No additional metadata is needed.

Only corrections of one error cluster are withdrawn; the number of alternatives per correction and the depth are bounded.
"""
import numpy as np
from numba import njit

from . import codec as C, recover
from .codec import _check_rows, _toggle, P_P


@njit(cache=True)
def enumerate_admissible(bits, nbits, PAR, g_from, g_to, p_lo, p_hi, Lmax, max_hyp, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen,
                         ref_cols, mvalid, mtref, mcrc, cand, res):
    """All admissible bursts (up to len(cand) of them) in the order L, p, pattern. res = [n_found, n_tested, budget_exhausted]."""
    P = PAR[P_P]
    st = np.zeros(3, dtype=np.int64)
    W = np.zeros(3 + P, dtype=np.int64)
    out = np.zeros(5, dtype=np.int64)
    dummy = np.zeros((1, 1, 1), dtype=np.int64)
    K = cand.shape[0]
    res[0] = 0; res[1] = 0; res[2] = 0
    tested = 0
    for L in range(1, Lmax + 1):
        npat = 1 if L <= 2 else (1 << (L - 2))
        for p in range(p_lo, p_hi + 1):
            if p + L > nbits:
                break
            for m in range(npat):
                _toggle(bits, L, p, m)
                ok = _check_rows(bits, nbits, PAR, g_from, g_to, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols,
                                 mvalid, mtref, mcrc, st, W, out, dummy) >= 0
                _toggle(bits, L, p, m)
                tested += 1
                if ok:
                    if res[0] < K:
                        cand[res[0], 0] = L; cand[res[0], 1] = p; cand[res[0], 2] = m
                    res[0] += 1
                if tested >= max_hyp or res[0] >= K:
                    res[1] = tested
                    res[2] = 1 if tested >= max_hyp else 0
                    return
    res[1] = tested


def _window(bits, shape, params, meta, ref_cols, g_fail_expected, confirm):
    """First failing row of `bits` and its search window [p_lo, p_hi] with the checkpoints needed by the kernels."""
    nz, ny, nx = shape
    ng = nz * ny
    par = params.array(nz, ny, nx)
    recon = np.zeros(shape, np.int64); dcen = np.zeros(shape, np.int64)
    st = np.zeros(3, np.int64); W = np.zeros(3 + params.P, np.int64)
    cp_pos = np.zeros(ng, np.int64); cp_sig = np.zeros(ng, np.int64); cp_gam = np.zeros(ng, np.int64)
    cp_W = np.zeros((ng, 3 + params.P), np.int64)
    verified = np.zeros(ng, np.uint8)
    mvalid = meta.valid.astype(np.uint8).copy(); mtref = meta.tref.astype(np.int64); mcrc = meta.crc.astype(np.int64)
    info = np.zeros(2, np.int64)
    nbits = int(bits.shape[0])
    g_fail = C.scan_rows(bits, nbits, par, 0, st, W, recon, dcen, ref_cols, mvalid, mtref, mcrc, ng, cp_pos, cp_sig, cp_gam, cp_W,
                         verified, info)
    if g_fail != g_fail_expected:
        return None
    ok_rows = np.nonzero(verified[:g_fail])[0]
    g_s = int(ok_rows[-1]) + 1 if len(ok_rows) else 0
    p_lo = int(cp_pos[g_s])
    p_hi = int(info[1]) if info[0] == 0 else nbits - 1
    return dict(par=par, nbits=nbits, g_s=g_s, g_chk=min(g_fail + confirm, ng - 1), p_lo=p_lo, p_hi=p_hi, recon=recon, dcen=dcen,
                cp_pos=cp_pos, cp_sig=cp_sig, cp_gam=cp_gam, cp_W=cp_W, mvalid=mvalid, mtref=mtref, mcrc=mcrc)


def recover_bt(rx_bits, shape, params, meta, ref_cols, depth=2, n_alt=6, Lmax=10, confirm=1, max_hyp=4_000_000, bt_budget=None,
               _left=None, **kw):
    """recover.recover plus backtracking. depth = number of nested withdrawals; n_alt = alternatives tried per withdrawn correction;
    bt_budget = maximum number of hypotheses spent on backtracking in one call (enumerations and re-runs; None = unlimited)."""
    r = recover.recover(rx_bits, shape, params, meta, ref_cols, Lmax=Lmax, confirm=confirm, max_hyp=max_hyp, **kw)
    if _left is None:
        _left = [float('inf') if bt_budget is None else bt_budget]
    else:
        _left[0] -= r['tested']                        # a re-run inside backtracking counts against the budget
    if depth <= 0 or r['status'] != 'unrecovered' or not r['events'] or _left[0] <= 0:
        return r
    rx0 = np.ascontiguousarray(rx_bits, dtype=np.uint8)
    events = r['events']
    tested = r['tested']
    # state before correction i: the received stream with the corrections 0..i-1 applied
    for i in range(len(events) - 1, -1, -1):
        ev = events[i]
        if ev.get('kind'):                     # joint (two-cluster) corrections are not withdrawn
            continue
        before = rx0.copy()
        for e in events[:i]:
            before[np.asarray(e['flips'], dtype=np.int64)] ^= 1
        w = _window(before, shape, params, meta, ref_cols, ev['g_fail'], ev.get('confirm', confirm))
        if w is None:
            continue
        cand = np.zeros((n_alt + 1, 3), np.int64)
        res = np.zeros(3, np.int64)
        if _left[0] <= 0:
            break
        enumerate_admissible(before, w['nbits'], w['par'], w['g_s'], w['g_chk'], w['p_lo'], w['p_hi'], Lmax, int(min(max_hyp, _left[0])), w['cp_pos'],
                             w['cp_sig'], w['cp_gam'], w['cp_W'], w['recon'], w['dcen'], ref_cols, w['mvalid'], w['mtref'],
                             w['mcrc'], cand, res)
        tested += int(res[1])
        _left[0] -= int(res[1])
        used = sorted(int(x) for x in ev['flips'])
        for k in range(min(int(res[0]), n_alt + 1)):
            L, p, m = (int(v) for v in cand[k])
            fl = C.flips_of(L, p, m)
            if sorted(fl) == used:
                continue
            alt = before.copy()
            alt[np.asarray(fl, dtype=np.int64)] ^= 1
            if _left[0] <= 0:
                break
            r2 = recover_bt(alt, shape, params, meta, ref_cols, depth - 1, n_alt, Lmax, confirm, max_hyp, None, _left, **kw)
            tested += r2['tested']
            if r2['status'] in ('recovered', 'clean', 'false_alarm'):
                ev2 = dict(ev); ev2['flips'] = fl; ev2['L'] = L; ev2['p'] = p; ev2['backtracked'] = True
                return {'bits': r2['bits'], 'events': events[:i] + [ev2] + r2['events'], 'false_alarms': r2['false_alarms'],
                        'status': 'recovered', 'tested': tested, 'g_unrecovered': -1, 'diag': r['diag'], 'backtracked': True}
    r = dict(r)
    r['tested'] = tested
    r['backtracked'] = False
    return r


def recover_two_pass(rx_bits, shape, params, meta, ref_cols, depth=2, n_alt=6, Lmax=10, confirm=2, confirm_fallback=1,
                     max_hyp=4_000_000, bt_budget=None, **kw):
    """The receiver with backtracking, followed by a second pass if (and only if) the first pass gives up.

    Pass 1 is recover_bt with `confirm` confirmation rows. A result that pass 1 reports as a success is returned unchanged.
    Pass 2 starts again from the received stream, without backtracking; at a failing row for which no single-cluster hypothesis
    is admissible with `confirm` rows it tries `confirm_fallback` rows before the joint search. It is used only with protected
    records: with plain records a damaged record cannot be distinguished from a failing row, and a weaker confirmation would
    make false corrections more likely. If pass 2 gives up as well, the result of pass 1 is returned."""
    r1 = recover_bt(rx_bits, shape, params, meta, ref_cols, depth=depth, n_alt=n_alt, Lmax=Lmax, confirm=confirm, max_hyp=max_hyp,
                    bt_budget=bt_budget, **kw)
    r1 = dict(r1, second_pass=False, first_status=r1['status'])
    if not meta.protected or r1['status'] not in ('unrecovered', 'budget'):
        return r1
    r2 = recover.recover(rx_bits, shape, params, meta, ref_cols, Lmax=Lmax, confirm=confirm, max_hyp=max_hyp,
                         confirm_fallback=confirm_fallback, **kw)
    tested = r1['tested'] + r2['tested']
    if r2['status'] in ('unrecovered', 'budget', 'max_errors'):
        return dict(r1, tested=tested)
    return dict(r2, tested=tested, second_pass=True, first_status=r1['status'])
