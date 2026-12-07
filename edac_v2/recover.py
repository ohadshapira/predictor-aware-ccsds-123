"""Receiver-side detection, localisation and correction by bit-level hypothesis testing.

Algorithm (all decisions are made from the received bits and the metadata only):
  1. Decode row by row (raster order; the only order valid for the standard's sequential weight update) keeping a checkpoint
     (bit position, accumulator, counter, weight vector) at the start of every row.
  2. After each row, compare the recomputed CRC-16 (over the mapped indices) and the reconstructed reference sample with the
     metadata record of that row. The first failing row g* bounds the first error: everything before the last verified row is
     bit-exact, so the first flipped bit lies in [start of the first unverified row, end of the parse of g*].
  3. Hypothesis test: for burst length L = 1, 2, ... Lmax, for every start position p in that range and every pattern of the
     window (first and last bit flipped), flip the bits, re-decode the unverified rows from the checkpoint and accept the
     hypothesis if every row validates (32 check bits per row: CRC-16 + 16-bit reference sample). The shortest passing L is
     used; several passing hypotheses are reported as ambiguity (the first one is applied).
  4. Apply the correction, rewind to the checkpoint and continue -> sequential recovery of several separated errors.
  5. If no hypothesis passes: if the stream is still aligned after the row (the next verifiable row validates) the failure was
     a false alarm (e.g. corrupted metadata) and the record is marked untrusted; otherwise the error is declared unrecoverable
     and decoding stops there.
No candidate heuristics, no probabilistic model: a correction is applied only if it makes the metadata check pass.
"""
import numpy as np

from . import codec as C


def recover(rx_bits, shape, params, meta, ref_cols, Lmax=10, max_errors=8, max_hyp=4_000_000, confirm=1,
            step6=False, L2max=6, Lsame=2, lam1=13.0, lam2=0.01, tau=None, max_hyp_joint=3_000_000, diag='auto',
            confirm_fallback=None):
    """confirm = number of rows AFTER the failing row that must also validate for a hypothesis to be accepted (alignment
    confirmation: a wrong flip pattern that passes the CRC by chance leaves the parse misaligned, so the next row fails).
    confirm_fallback = None, or a smaller number of confirmation rows that is tried at a failing row only if no single-cluster
    hypothesis is admissible with `confirm` rows. With two confirmation rows the correct hypothesis is rejected if the next error
    lies exactly two rows further, because the second confirmation row then contains that error."""
    # diag=True: always run the diagonal pass (error if the weights are adaptive); 'auto': run it whenever a row fails and the
    # weights are static (the only case in which a diagonal reconstruction reproduces the encoder state); False: never.
    if diag is True and not params.static_weights:
        raise ValueError('the diagonal pass requires static weights (nu_min >= omega + 2); with adaptive weights a diagonal '
                         'reconstruction does not reproduce the encoder state')
    use_diag = bool(diag is True or (diag == 'auto' and params.static_weights))
    if step6 == 'protected_only':          # the rule of Section 2.5: the joint search is used only with protected records
        step6 = bool(meta.protected)
    nz, ny, nx = shape
    ng = nz * ny
    par = params.array(nz, ny, nx)
    bits = np.ascontiguousarray(rx_bits, dtype=np.uint8).copy()
    nbits = int(bits.shape[0])
    P = params.P
    recon = np.zeros(shape, np.int64)
    dcen = np.zeros(shape, np.int64)
    st = np.zeros(3, np.int64)
    W = np.zeros(3 + P, np.int64)
    cp_pos = np.zeros(ng, np.int64); cp_sig = np.zeros(ng, np.int64); cp_gam = np.zeros(ng, np.int64)
    cp_W = np.zeros((ng, 3 + P), np.int64)
    verified = np.zeros(ng, np.uint8)
    mvalid = meta.valid.astype(np.uint8).copy()
    mtref = meta.tref.astype(np.int64)
    mcrc = meta.crc.astype(np.int64)
    info = np.zeros(2, np.int64)

    events, false_alarms, diag_log = [], [], []
    status = 'clean'
    tested_total = 0
    g_unrec = -1
    g_cur = 0
    guard = 0
    while guard < 4 * ng + 50:
        guard += 1
        g_fail = C.scan_rows(bits, nbits, par, g_cur, st, W, recon, dcen, ref_cols, mvalid, mtref, mcrc, ng,
                             cp_pos, cp_sig, cp_gam, cp_W, verified, info)
        if g_fail < 0:
            break
        ok_rows = np.nonzero(verified[:g_fail])[0]
        g_s = int(ok_rows[-1]) + 1 if len(ok_rows) else 0
        p_lo = int(cp_pos[g_s])
        p_hi = int(info[1]) if info[0] == 0 else nbits - 1
        res = np.zeros(6, np.int64)
        g_chk = min(g_fail + confirm, ng - 1)
        p_hi_s = p_hi
        p_lo_s = p_lo
        dinfo = None
        if use_diag:                                           # the diagonal pass runs for EVERY detected row failure
            dinfo = _diag_span(bits, nbits, par, shape, g_s, g_fail, bool(info[0] == 1), p_lo, p_hi, ref_cols, mvalid, mtref, recon, dcen, st, W,
                               cp_pos, cp_sig, cp_gam, cp_W, verified, mcrc)
            diag_log.append(dinfo)
            if dinfo['applied']:
                p_hi_s = dinfo['p_hi2']
        C.search_burst_hypotheses(bits, nbits, par, g_s, g_chk, p_lo_s, p_hi_s, Lmax, max_hyp, cp_pos, cp_sig, cp_gam, cp_W,
                                  recon, dcen, ref_cols, mvalid, mtref, mcrc, res)
        tested_total += int(res[4])
        if res[3] == 0 and p_hi_s < p_hi:                      # the narrowed span contained no admissible hypothesis: full span
            dinfo['fallback'] = True
            res = np.zeros(6, np.int64)
            C.search_burst_hypotheses(bits, nbits, par, g_s, g_chk, p_lo, p_hi, Lmax, max_hyp, cp_pos, cp_sig, cp_gam, cp_W,
                                      recon, dcen, ref_cols, mvalid, mtref, mcrc, res)
            tested_total += int(res[4])
        n_confirm = confirm
        exhausted = int(res[5])
        if res[3] == 0 and confirm_fallback is not None and min(g_fail + confirm_fallback, ng - 1) < g_chk:
            g_fb = min(g_fail + confirm_fallback, ng - 1)
            for hi in ([p_hi_s, p_hi] if p_hi_s < p_hi else [p_hi]):          # narrowed span first, as above
                res = np.zeros(6, np.int64)
                C.search_burst_hypotheses(bits, nbits, par, g_s, g_fb, p_lo, hi, Lmax, max_hyp, cp_pos, cp_sig, cp_gam, cp_W,
                                          recon, dcen, ref_cols, mvalid, mtref, mcrc, res)
                tested_total += int(res[4])
                if res[3] > 0:
                    break
            if res[3] > 0:
                g_chk, n_confirm = g_fb, confirm_fallback
            else:
                res[5] = max(exhausted, int(res[5]))
        if res[3] > 0:
            L, p, m = int(res[0]), int(res[1]), int(res[2])
            flips = C.flips_of(L, p, m)
            bits[flips] ^= 1
            ratio = None
            if step6:
                refr = _ref_per_row(bits, nbits, par, g_s, ny, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid, mtref,
                                    mcrc, verified)
                if refr:
                    tot = C.rows_cost(bits, nbits, par, g_s, g_chk, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid,
                                      mtref, mcrc)
                    ratio = tot / (refr * (g_chk - g_s + 1)) if tot >= 0 else None
            events.append({'g_fail': g_fail, 'g_start': g_s, 'L': L, 'p': p, 'flips': flips, 'n_pass': int(res[3]),
                           'tested': int(res[4]), 'ratio': ratio, 'confirm': n_confirm})
            status = 'recovered'
            if len(events) > max_errors:
                status = 'max_errors'
                break
            st[0], st[1], st[2] = cp_pos[g_s], cp_sig[g_s], cp_gam[g_s]
            W[:] = cp_W[g_s]
            g_cur = g_s
            continue
        # no hypothesis passes
        if res[5]:
            status = 'budget'
        if g_fail + 1 >= ng or info[0] == 1:
            status = 'unrecovered' if status != 'budget' else 'budget'
            g_unrec = g_fail
            break
        # the hypothesis search overwrote the reconstruction of rows g_s..g_chk with trial data: decode them again from the
        # checkpoint (unmodified bits) so that recon/dcen/state are those of the received parse before testing alignment
        st[0], st[1], st[2] = cp_pos[g_s], cp_sig[g_s], cp_gam[g_s]
        W[:] = cp_W[g_s]
        C.scan_rows(bits, nbits, par, g_s, st, W, recon, dcen, ref_cols, mvalid, mtref, mcrc, g_fail - g_s + 1,
                    cp_pos, cp_sig, cp_gam, cp_W, verified, info)
        info2 = np.zeros(2, np.int64)
        r = C.scan_rows(bits, nbits, par, g_fail + 1, st, W, recon, dcen, ref_cols, mvalid, mtref, mcrc, 1,
                        cp_pos, cp_sig, cp_gam, cp_W, verified, info2)
        if step6 and g_chk > g_fail:
            aligned = r < 0
            ev = _step6_search(bits, nbits, par, g_s, g_fail, g_chk, p_lo, p_hi, aligned, Lmax, L2max, Lsame, max_hyp_joint,
                               cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid, mtref, mcrc, verified, lam1, lam2, tau,
                               ny)
            tested_total += ev['tested']
            if ev['flips'] is not None:
                bits[ev['flips']] ^= 1
                events.append({'g_fail': g_fail, 'g_start': g_s, 'L': ev['L'], 'p': int(ev['flips'][0]), 'flips': list(ev['flips']),
                               'n_pass': ev['n_pass'], 'tested': ev['tested'], 'kind': ev['kind'], 'E': ev['E'], 'ratio': ev['ratio']})
                status = 'recovered'
                if len(events) > max_errors:
                    status = 'max_errors'
                    break
                st[0], st[1], st[2] = cp_pos[g_s], cp_sig[g_s], cp_gam[g_s]
                W[:] = cp_W[g_s]
                g_cur = g_s
                continue
            # the joint search overwrote the reconstruction of the checked rows: restore the received parse
            st[0], st[1], st[2] = cp_pos[g_s], cp_sig[g_s], cp_gam[g_s]
            W[:] = cp_W[g_s]
            C.scan_rows(bits, nbits, par, g_s, st, W, recon, dcen, ref_cols, mvalid, mtref, mcrc, g_fail - g_s + 2,
                        cp_pos, cp_sig, cp_gam, cp_W, verified, info2)
            r = 0 if not aligned else -1
        if r >= 0:
            status = 'unrecovered' if status != 'budget' else 'budget'
            g_unrec = g_fail
            break
        mvalid[g_fail] = 0
        false_alarms.append(g_fail)
        if status == 'clean':
            status = 'false_alarm'
        g_cur = g_fail + 2
    return {'bits': bits, 'events': events, 'false_alarms': false_alarms, 'status': status, 'tested': tested_total,
            'g_unrecovered': g_unrec, 'diag': diag_log}


def _diag_span(bits, nbits, par, shape, g_s, g_fail, ran_out, p_lo, p_hi, ref_cols, mvalid, mtref, recon, dcen, st, W,
               cp_pos, cp_sig, cp_gam, cp_W, verified, mcrc):
    """Diagonal-major localization (static weights). The stream is parsed once into mapped indices; band z of the failing row is
    reconstructed in diagonal-major order and the reference samples are compared with the metadata. With d* the first diagonal
    on which a reference sample mismatches and c_2 the last suspect column of the row-major pass, the first corrupted sample of
    row r* has the column c <= c_max = min(c_2, d* - r*), and a column c > c_cert, where the columns <= c_cert are certified by
    passing anchors of rows >= r*. If the stream is still aligned after the failing row (the next row validates) the corrupted bits
    lie in the codewords of the columns 0 .. c_max (upper bound only; c_lo and p_lo2 are diagnostics), i.e. before p_hi2.
    Returns a dict; 'applied' is True if the span was narrowed."""
    nz, ny, nx = shape
    z, r = g_fail // ny, g_fail % ny
    out = {'g_fail': g_fail, 'applied': False, 'aligned': None, 'c_max': nx - 1, 'S_cols': nx, 'd_star': None,
           'span_full': p_hi - p_lo + 1, 'span_narrow': p_hi - p_lo + 1, 'p_hi2': p_hi, 'p_lo2': p_lo, 'c_lo': 0,
           'fallback': False, 'fallback_lower': False, 'ran': False}
    if g_fail + 1 >= nz * ny or g_s != g_fail:        # rows before g_fail without a record cannot be certified
        return out
    cref = int(ref_cols[g_fail])
    rm = int(par[C.P_REFMASK])
    c2 = cref if (mvalid[g_fail] and (int(recon[z, r, cref]) & rm) != int(mtref[g_fail])) else nx - 1
    # alignment: does the next row validate when decoded from the end of the failing row (as parsed)?
    info2 = np.zeros(2, np.int64)
    rr = C.scan_rows(bits, nbits, par, g_fail + 1, st, W, recon, dcen, ref_cols, mvalid, mtref, mcrc, 1,
                     cp_pos, cp_sig, cp_gam, cp_W, verified, info2)
    out['aligned'] = bool(rr < 0)
    if ran_out:
        return out
    delta = np.zeros(shape, np.int64)
    pos = np.zeros(nz * ny * nx + 1, np.int64)
    n = C.entropy_decode(bits, nbits, par, delta, pos)
    idx = (z * ny + r) * nx
    if n <= idx + nx:
        return out
    rc, dc = recon.copy(), dcen.copy()
    C.diag_band(z, delta, rc, dc, par)
    # Only anchors whose reconstruction is influenced by the FIRST error alone may be used: the rows after g_fail count as long as
    # their mapped indices are certified by their row check (so that their parse is exact); the first uncertified row ends the range.
    crcs = np.zeros(nz * ny, np.int64)
    C.row_crcs(delta, par, crcs)
    g_end = g_fail + 1
    while g_end < (z + 1) * ny and (g_end + 1) * nx <= n and mvalid[g_end] and int(crcs[g_end]) == int(mcrc[g_end]):
        g_end += 1
    d_star = None
    c_cert = -1          # columns 0..c_cert of row r are certified by passing anchors (see below)
    for g in range(z * ny, g_end):
        rw = g - z * ny
        if not mvalid[g]:
            continue
        ca = int(ref_cols[g])
        if (int(rc[z, rw, ca]) & rm) != int(mtref[g]):
            d = rw + ca
            if d_star is None or d < d_star:
                d_star = d
        elif rw >= r:
            # a passing anchor (rw, ca) certifies every sample (r', c') with r' <= rw and r' + c' <= rw + ca: an error there
            # influences samples on its own diagonal or later ones, one column further left per row, and would reach the anchor
            c_cert = max(c_cert, ca + rw - r)
    out['d_star'] = d_star
    out['ran'] = True
    if d_star is None or not out['aligned']:           # a misaligned parse cannot be narrowed (the codewords after the error are wrong)
        return out
    # The search uses the sound UPPER bound only. The lower bound from passing anchors (columns <= c_cert certified) is recorded
    # for diagnosis (c_lo, p_lo2) but NOT used: in the experiments it was wrong in 40-50 % of the narrowed trials, and a search
    # restricted by it can accept a wrong hypothesis inside the restricted span.
    c_max = min(c2, d_star - r)
    if c_max < 0:
        return out
    p_hi2 = int(pos[idx + c_max + 1]) - 1
    if p_hi2 < p_lo:
        return out
    p_hi2 = min(p_hi2, p_hi)
    c_lo = min(c_cert + 1, c_max)
    p_lo2 = max(p_lo, int(pos[idx + c_lo]))
    out.update(applied=True, c_max=c_max, c_lo=c_lo, S_cols=c_max + 1, p_hi2=p_hi2, p_lo2=p_lo2, span_narrow=p_hi2 - p_lo + 1)
    return out


def _ref_per_row(bits, nbits, par, g_s, ny, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid, mtref, mcrc, verified):
    """Mean cost per row of the (up to 8) verified rows of the same band that precede row g_s; None if fewer than 3."""
    band0 = (g_s // ny) * ny
    n = 0
    while n < 8 and g_s - n - 1 >= band0 and verified[g_s - n - 1]:
        n += 1
    if n < 3:
        return None
    return C.rows_cost(bits, nbits, par, g_s - n, g_s - 1, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid, mtref,
                       mcrc) / n


def _step6_search(bits, nbits, par, g_s, g_f, g_chk, p_lo, p_hi, aligned, Lmax, L2max, Lsame, max_hyp, cp_pos, cp_sig, cp_gam, cp_W,
                  recon, dcen, ref_cols, mvalid, mtref, mcrc, verified, lam1, lam2, tau, ny):
    """Joint two-error search + minimal-energy selection. Returns dict(flips|None, L, n_pass, tested, kind, E, ratio)."""
    cand = np.zeros((64, 8), np.int64)
    res = np.zeros(3, np.int64)
    pool = []                      # (E, flips, L, kind, ratio, n_pass)
    tested = 0
    n_all = 0
    nrows = g_chk - g_s + 1
    # reference cost per row from the preceding verified rows of the same band (up to 8)
    band0 = (g_s // ny) * ny
    n = 0
    while n < 8 and g_s - n - 1 >= band0 and verified[g_s - n - 1]:
        n += 1
    ref_total = None
    if n >= 3:
        ref_total = C.rows_cost(bits, nbits, par, g_s - n, g_s - 1, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid,
                                mtref, mcrc) / n * nrows

    def collect(kind_name):
        nonlocal n_all
        n_all += int(res[0])
        for k in range(min(int(res[0]), cand.shape[0])):
            L1, p1, m1, L2, p2, m2, c, _ = (int(v) for v in cand[k])
            fl = sorted(set(C.flips_of(L1, p1, m1)) ^ set(C.flips_of(L2, p2, m2)))
            ratio = c / ref_total if ref_total else None
            if tau is not None and ratio is not None and ratio > 1.0 + tau:
                continue
            E = lam1 * len(fl) + lam2 * c
            pool.append((E, fl, max(L1, L2), kind_name, ratio))

    if not aligned and g_f + 1 < len(cp_pos):
        res[:] = 0
        C.search_joint(0, bits, nbits, par, g_f, max(g_chk, g_f + 1), p_lo, p_hi, p_hi, Lmax, L2max, max_hyp, cp_pos, cp_sig, cp_gam,
                       cp_W, recon, dcen, ref_cols, mvalid, mtref, mcrc, cand, res)
        tested += int(res[1])
        collect('adjacent')
    if not pool or aligned:
        for Ls in range(1, Lsame + 1):
            res[:] = 0
            C.search_joint(1, bits, nbits, par, g_f, g_chk, p_lo, p_hi, p_hi + 64, Ls, Ls, max_hyp, cp_pos, cp_sig, cp_gam, cp_W,
                           recon, dcen, ref_cols, mvalid, mtref, mcrc, cand, res)
            tested += int(res[1])
            collect('same-row')
            if pool:
                break
    if not pool:
        return {'flips': None, 'L': 0, 'n_pass': n_all, 'tested': tested, 'kind': None, 'E': None, 'ratio': None}
    pool.sort(key=lambda t: (t[0], t[1]))
    E, fl, L, kind, ratio = pool[0]
    return {'flips': np.array(fl, dtype=np.int64), 'L': L, 'n_pass': len(pool), 'tested': tested, 'kind': kind, 'E': float(E),
            'ratio': ratio}
