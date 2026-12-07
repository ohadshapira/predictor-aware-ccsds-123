"""CCSDS 123.0-B-2 lossless codec (sample-adaptive entropy coder, BSQ order, full prediction, wide neighbour-oriented
local sums) written from the Blue Book (Issue 2, Feb 2019, with corrigenda) and numba-compiled.

Equation references are to the Blue Book:
  local sums Eq.20, local differences Eq.24-27, weight init Eq.33-34, prediction Eq.36-39, quantisation Eq.40-42 (lossless),
  weight update Eq.49-54, mapped index Eq.55-56, GPO2 codewords 5.4.3.2.2, statistics Eq.57-61, code selection Eq.62.

Scope / deliberate choices (documented in tracker E-05, PIPELINE_NOTES.md):
  * lossless only (m = 0), unsigned samples, no header (the header is irrelevant for the bit-error study),
    default weight initialisation, no weight-exponent offsets (varsigma = 0), sample-adaptive coder, BSQ order.
  * the compressed body is a plain bit array; fill bits at the end are not modelled.
  * no official reference bitstreams are available. Validated by lossless round trip, by internal consistency tests, by a
    line-by-line reading of the standard and, for this exact configuration, bit-for-bit against the independent high-level
    model ccsds123_i2_hlm (CEAS/tools/crossvalidate_hlm.py).

The codec exposes *row checkpoints* (bit position, accumulator, counter, weight vector at the start of every row) so that
a single row can be re-decoded after hypothesising a bit error (see recover.py).
"""
from dataclasses import dataclass

import numpy as np
from numba import njit

# indices into the int64 parameter array
P_D, P_OM, P_R, P_VMIN, P_VMAX, P_TINC, P_G0, P_GS, P_KPP, P_UMAX, P_P, P_NX, P_NY, P_NZ, P_SMIN, P_SMAX, P_SMID = range(17)
P_CRCW, P_CRCPOLY, P_REFMASK = 17, 18, 19          # row check: CRC width, CRC polynomial, mask of the reference-sample bits


@dataclass(frozen=True)
class CodecParams:
    D: int = 16            # dynamic range (bits)
    omega: int = 13        # weight resolution  (4..19)
    R: int = 40            # register size      (max(32, D+omega+2) .. 64)
    vmin: int = -1         # weight-update exponent range (-6 <= vmin <= vmax <= 9)
    vmax: int = 3
    tinc_log2: int = 6     # t_inc = 2**tinc_log2 (2^4..2^11)
    gamma0: int = 1        # initial count exponent (1..8)
    gamma_star: int = 6    # rescaling counter size (max(4, gamma0+1)..11)
    kpp: int = 3           # accumulator initialisation constant K'' (0..min(D-2,14))
    umax: int = 18         # unary length limit (8..32)
    P: int = 3             # number of previous bands used for prediction (0..15)
    # row record of the receiver (not part of the standard): CRC over the mapped indices of the row + low bits of the reference sample
    crc_width: int = 16    # 16 (CCITT 0x1021, the record of the paper), 24 (0x864CFB) or 32 (0x04C11DB7)
    crc_poly: int = 0x1021
    ref_bits: int = 16     # bits of the reference sample kept in the record (16 = the whole sample, 0 = none)

    @property
    def static_weights(self):
        """True if every weight increment is zero for any data: nu_min >= omega + 2 makes 2^rho > 2^(D+2) > |local difference|."""
        return self.vmin >= self.omega + 2

    def validate(self):
        assert 4 <= self.omega <= 19 and max(32, self.D + self.omega + 2) <= self.R <= 62
        assert -6 <= self.vmin <= self.vmax <= 9 and 4 <= self.tinc_log2 <= 11
        assert 1 <= self.gamma0 <= 8 and max(4, self.gamma0 + 1) <= self.gamma_star <= 11
        assert 0 <= self.kpp <= min(self.D - 2, 14) and 8 <= self.umax <= 32 and 0 <= self.P <= 15

    def array(self, nz, ny, nx):
        self.validate()
        return np.array([self.D, self.omega, self.R, self.vmin, self.vmax, 1 << self.tinc_log2, self.gamma0,
                         self.gamma_star, self.kpp, self.umax, self.P, nx, ny, nz,
                         0, (1 << self.D) - 1, 1 << (self.D - 1),
                         self.crc_width, self.crc_poly, (1 << self.ref_bits) - 1], dtype=np.int64)


# --------------------------------------------------------------------------------------------- CRC / helpers
@njit(cache=True)
def crc_update(crc, value, nbits, width, poly):
    """MSB-first bitwise CRC update with the `nbits` low bits of `value`."""
    mask = (1 << width) - 1
    for i in range(nbits - 1, -1, -1):
        bit = (value >> i) & 1
        top = ((crc >> (width - 1)) & 1) ^ bit
        crc = (crc << 1) & mask
        if top:
            crc ^= poly
    return crc


# --------------------------------------------------------------------------------------------- row kernel
@njit(cache=True)
def row_kernel(mode, z, y, cube, recon, dcen, W, st, bits, nbits, PAR, ref_col, ref_expect, out):
    """Encode (mode 0) or decode (mode 1) one row (z, y).

    st   : int64[3]  = [bit position, accumulator Sigma, counter Gamma]   (updated in place)
    W    : int64[3+P] weight vector (updated in place; (re)initialised at the first sample of a band)
    out  : int64[5]  = [CRC-16 over the row's mapped indices, reconstructed sample at ref_col, #invalid samples,
                        cost = sum of bit lengths of the row's mapped indices, #non-zero weight increments]
    returns 0 = ok, 1 = ran out of bits, 2 = early exit (reference sample != ref_expect)
    """
    D = PAR[P_D]; Om = PAR[P_OM]; R = PAR[P_R]; vmin = PAR[P_VMIN]; vmax = PAR[P_VMAX]; tinc = PAR[P_TINC]
    g0 = PAR[P_G0]; gs = PAR[P_GS]; kpp = PAR[P_KPP]; umax = PAR[P_UMAX]; P = PAR[P_P]
    NX = PAR[P_NX]; smin = PAR[P_SMIN]; smax = PAR[P_SMAX]; smid = PAR[P_SMID]
    Pst = z if z < P else P
    C = 3 + Pst
    pos = st[0]
    sigma_acc = st[1]
    gamma = st[2]
    CW = PAR[P_CRCW]; CP = PAR[P_CRCPOLY]; RM = PAR[P_REFMASK]
    crc = (1 << CW) - 1
    tref = -1
    invalid = 0
    cost = 0
    wchg = 0                                         # number of non-zero weight increments (0 for static weights)
    modmask = (1 << R) - 1
    half = 1 << (R - 1)
    wmin = -(1 << (Om + 2))
    wmax = (1 << (Om + 2)) - 1
    hi_lo = (1 << (Om + 2)) * smin
    hi_hi = (1 << (Om + 2)) * smax + (1 << (Om + 1))
    U = np.zeros(3 + P, dtype=np.int64)

    for x in range(NX):
        t = y * NX + x
        sigma = 0
        sbreve = 0
        if t == 0:
            # band start: initial weights (Eq.33-34), statistics (Eq.57-59)
            for i in range(W.shape[0]):
                W[i] = 0
            if Pst >= 1:
                W[3] = 7 << (Om - 3)
                for i in range(2, Pst + 1):
                    W[2 + i] = W[1 + i] >> 3
            gamma = 1 << g0
            sigma_acc = ((3 * (1 << (kpp + 6)) - 49) * gamma) >> 7
            if P > 0 and z > 0:
                sbreve = 2 * recon[z - 1, 0, 0]
            else:
                sbreve = 2 * smid
        else:
            # local sum (Eq.20, wide neighbour-oriented)
            if y == 0:
                sigma = 4 * recon[z, 0, x - 1]
            elif x == 0:
                sigma = 2 * (recon[z, y - 1, 0] + recon[z, y - 1, 1])
            elif x == NX - 1:
                sigma = recon[z, y, x - 1] + recon[z, y - 1, x - 1] + 2 * recon[z, y - 1, x]
            else:
                sigma = recon[z, y, x - 1] + recon[z, y - 1, x - 1] + recon[z, y - 1, x] + recon[z, y - 1, x + 1]
            # directional local differences (Eq.25-27)
            if y == 0:
                U[0] = 0; U[1] = 0; U[2] = 0
            else:
                U[0] = 4 * recon[z, y - 1, x] - sigma
                if x > 0:
                    U[1] = 4 * recon[z, y, x - 1] - sigma
                    U[2] = 4 * recon[z, y - 1, x - 1] - sigma
                else:
                    U[1] = 4 * recon[z, y - 1, x] - sigma
                    U[2] = 4 * recon[z, y - 1, x] - sigma
            for i in range(1, Pst + 1):                       # central local differences of previous bands (Eq.24, 28)
                U[2 + i] = dcen[z - i, y, x]
            dhat = 0
            for i in range(C):
                dhat += W[i] * U[i]                            # Eq.36
            arg = dhat + (1 << Om) * (sigma - 4 * smid)        # Eq.37
            m = ((arg + half) & modmask) - half
            stilde = m + (1 << (Om + 2)) * smid + (1 << (Om + 1))
            if stilde < hi_lo:
                stilde = hi_lo
            elif stilde > hi_hi:
                stilde = hi_hi
            sbreve = stilde >> (Om + 1)                        # Eq.38
        shat = sbreve >> 1                                     # Eq.39
        theta = min(shat - smin, smax - shat)                  # Eq.56 (lossless)

        # ------------------------------------------------------------------ code / decode the mapped index
        if mode == 0:
            s = cube[z, y, x]
            q = s - shat
            aq = q if q >= 0 else -q
            if aq > theta:
                delta = aq + theta
            elif ((sbreve & 1) == 0 and q >= 0) or ((sbreve & 1) == 1 and q <= 0):
                delta = 2 * aq
            else:
                delta = 2 * aq - 1
            if t == 0:
                for i in range(D - 1, -1, -1):
                    bits[pos] = (delta >> i) & 1
                    pos += 1
            else:
                thr = sigma_acc + ((49 * gamma) >> 7)
                k = 0
                if 2 * gamma <= thr:
                    for kk in range(1, D - 1):
                        if (gamma << kk) <= thr:
                            k = kk
                        else:
                            break
                u = delta >> k
                if u < umax:
                    for i in range(u):
                        bits[pos] = 0
                        pos += 1
                    bits[pos] = 1
                    pos += 1
                    for i in range(k - 1, -1, -1):
                        bits[pos] = (delta >> i) & 1
                        pos += 1
                else:
                    for i in range(umax):
                        bits[pos] = 0
                        pos += 1
                    for i in range(D - 1, -1, -1):
                        bits[pos] = (delta >> i) & 1
                        pos += 1
        else:
            if t == 0:
                if pos + D > nbits:
                    st[0] = pos; st[1] = sigma_acc; st[2] = gamma
                    return 1
                delta = 0
                for i in range(D):
                    delta = (delta << 1) | bits[pos]
                    pos += 1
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
                    if pos >= nbits:
                        st[0] = pos; st[1] = sigma_acc; st[2] = gamma
                        return 1
                    b = bits[pos]
                    pos += 1
                    if b == 1:
                        break
                    u += 1
                nread = D if escaped else k
                if pos + nread > nbits:
                    st[0] = pos; st[1] = sigma_acc; st[2] = gamma
                    return 1
                low = 0
                for i in range(nread):
                    low = (low << 1) | bits[pos]
                    pos += 1
                delta = low if escaped else ((u << k) | low)
            # inverse mapping (Eq.55-56)
            if delta > 2 * theta:
                aq = delta - theta
                q = aq if (shat - smin) <= (smax - shat) else -aq
            elif (delta & 1) == 0:
                aq = delta >> 1
                q = aq if (sbreve & 1) == 0 else -aq
            else:
                aq = (delta + 1) >> 1
                q = -aq if (sbreve & 1) == 0 else aq
            s = shat + q
            if s < smin:
                s = smin
                invalid += 1
            elif s > smax:
                s = smax
                invalid += 1

        recon[z, y, x] = s
        crc = crc_update(crc, delta, D, CW, CP)
        v = delta                                     # cost proxy of the row: sum of bit lengths of the mapped indices
        while v > 0:                                  # (~ code length; used by the Step-6 energy, see recover.py)
            cost += 1
            v >>= 1
        if x == ref_col:
            tref = s & RM
            if ref_expect >= 0 and (s & RM) != ref_expect:
                st[0] = pos; st[1] = sigma_acc; st[2] = gamma
                out[0] = crc; out[1] = tref; out[2] = invalid; out[3] = cost; out[4] = wchg
                return 2

        if t > 0:
            dcen[z, y, x] = 4 * s - sigma
            # weight update (Eq.49-54), varsigma = 0
            e = 2 * s - sbreve
            sgn = 1 if e >= 0 else -1
            fl = (t - NX) // tinc
            rho = vmin + fl
            if rho < vmin:
                rho = vmin
            elif rho > vmax:
                rho = vmax
            rho += D - Om
            for i in range(C):
                d = sgn * U[i]
                if rho >= 0:
                    dw = (d + (1 << rho)) >> (rho + 1)
                else:
                    dw = ((d << (-rho)) + 1) >> 1
                if dw != 0:
                    wchg += 1
                w = W[i] + dw
                if w < wmin:
                    w = wmin
                elif w > wmax:
                    w = wmax
                W[i] = w
            # statistics update (Eq.60-61)
            if gamma < (1 << gs) - 1:
                sigma_acc += delta
                gamma += 1
            else:
                sigma_acc = (sigma_acc + delta + 1) >> 1
                gamma = (gamma + 1) >> 1
        else:
            dcen[z, y, x] = 0

    st[0] = pos; st[1] = sigma_acc; st[2] = gamma
    out[0] = crc; out[1] = tref; out[2] = invalid; out[3] = cost; out[4] = wchg
    return 0


# --------------------------------------------------------------------------------------------- drivers
@njit(cache=True)
def encode_cube(cube, PAR, bits, row_start, row_crc, row_tref, ref_cols):
    """Encode cube[z, y, x] (BSQ). Fills bits, row_start[NZ*NY+1], per-row CRC-16 of mapped indices and reference sample."""
    NZ = PAR[P_NZ]; NY = PAR[P_NY]; P = PAR[P_P]
    recon = np.zeros(cube.shape, dtype=np.int64)
    dcen = np.zeros(cube.shape, dtype=np.int64)
    W = np.zeros(3 + P, dtype=np.int64)
    st = np.zeros(3, dtype=np.int64)
    out = np.zeros(5, dtype=np.int64)
    for z in range(NZ):
        for y in range(NY):
            g = z * NY + y
            row_start[g] = st[0]
            row_kernel(0, z, y, cube, recon, dcen, W, st, bits, 1 << 62, PAR, ref_cols[g], -1, out)
            row_crc[g] = out[0]
            row_tref[g] = out[1]
    row_start[NZ * NY] = st[0]
    return st[0]


@njit(cache=True)
def decode_all(bits, nbits, PAR, recon):
    """Tolerant full decode (used for the 'no recovery' baseline). Stops at the first out-of-bits row; remaining samples stay 0.
    Returns (number of rows fully decoded, number of invalid samples)."""
    NZ = PAR[P_NZ]; NY = PAR[P_NY]; P = PAR[P_P]
    dcen = np.zeros(recon.shape, dtype=np.int64)
    W = np.zeros(3 + P, dtype=np.int64)
    st = np.zeros(3, dtype=np.int64)
    out = np.zeros(5, dtype=np.int64)
    dummy = np.zeros((1, 1, 1), dtype=np.int64)
    invalid = 0
    done = 0
    for z in range(NZ):
        for y in range(NY):
            status = row_kernel(1, z, y, dummy, recon, dcen, W, st, bits, nbits, PAR, -1, -1, out)
            invalid += out[2]
            if status != 0:
                return done, invalid
            done += 1
    return done, invalid


@njit(cache=True)
def scan_rows(bits, nbits, PAR, g0, st, W, recon, dcen, ref_cols, mvalid, mtref, mcrc, max_rows,
              cp_pos, cp_sig, cp_gam, cp_W, verified, info):
    """Decode rows g0.. with the state (st, W) that holds the checkpoint of row g0, validating each row against the metadata.
    Checkpoints (state BEFORE each row) are stored. Stops at the first failing verifiable row.
    returns the failing global row, or -1 if no failure within max_rows / the image.  info[0] = status of the failing row
    (0 mismatch, 1 ran out of bits); info[1] = bit position after the failing row (end of its parse)."""
    NZ = PAR[P_NZ]; NY = PAR[P_NY]
    dummy = np.zeros((1, 1, 1), dtype=np.int64)
    out = np.zeros(5, dtype=np.int64)
    last = g0 + max_rows
    if last > NZ * NY:
        last = NZ * NY
    for g in range(g0, last):
        z = g // NY
        y = g % NY
        cp_pos[g] = st[0]; cp_sig[g] = st[1]; cp_gam[g] = st[2]
        for i in range(W.shape[0]):
            cp_W[g, i] = W[i]
        status = row_kernel(1, z, y, dummy, recon, dcen, W, st, bits, nbits, PAR, ref_cols[g], -1, out)
        if status != 0:
            verified[g] = 0
            info[0] = 1
            info[1] = st[0]
            return g
        if mvalid[g]:
            if out[0] != mcrc[g] or out[1] != mtref[g]:
                verified[g] = 0
                info[0] = 0
                info[1] = st[0]
                return g
            verified[g] = 1
        else:
            verified[g] = 0
    return -1


@njit(cache=True)
def _check_rows(bits, nbits, PAR, g_from, g_to, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid, mtref, mcrc,
                st, W, out, dummy):
    """Decode rows g_from..g_to from the checkpoint of g_from and validate them. Returns -1 if a row fails (parse error, CRC or
    reference sample mismatch), otherwise the total cost (sum of bit lengths of the mapped indices of these rows, >= 0).
    On return st holds the state after row g_to (st[0] = start of the next row)."""
    st[0] = cp_pos[g_from]; st[1] = cp_sig[g_from]; st[2] = cp_gam[g_from]
    for i in range(W.shape[0]):
        W[i] = cp_W[g_from, i]
    NY = PAR[P_NY]
    total = 0
    for g in range(g_from, g_to + 1):
        z = g // NY
        y = g % NY
        if mvalid[g]:
            status = row_kernel(1, z, y, dummy, recon, dcen, W, st, bits, nbits, PAR, ref_cols[g], mtref[g], out)
            if status != 0:
                return -1
            if out[0] != mcrc[g] or out[1] != mtref[g]:
                return -1
        else:
            status = row_kernel(1, z, y, dummy, recon, dcen, W, st, bits, nbits, PAR, -1, -1, out)
            if status != 0:
                return -1
        total += out[3]
    return total


@njit(cache=True)
def search_burst_hypotheses(bits, nbits, PAR, g_from, g_to, p_lo, p_hi, Lmax, max_hyp, cp_pos, cp_sig, cp_gam, cp_W,
                            recon, dcen, ref_cols, mvalid, mtref, mcrc, res, L0=1):
    """Bit-level hypothesis test. A hypothesis is a burst of length L (L=1: one flipped bit; L>=2: first and last bit of the
    window flipped, interior bits in any of 2^(L-2) patterns) whose first bit lies in [p_lo, p_hi]. Hypotheses are tried by
    increasing L; a hypothesis passes if rows g_from..g_to then validate against the metadata. The search stops at the first L
    that has at least one passing hypothesis.
    res = [L, p, pattern, n_pass_at_L, n_tested, budget_exhausted]."""
    P = PAR[P_P]
    st = np.zeros(3, dtype=np.int64)
    W = np.zeros(3 + P, dtype=np.int64)
    out = np.zeros(5, dtype=np.int64)
    dummy = np.zeros((1, 1, 1), dtype=np.int64)
    res[0] = 0; res[1] = -1; res[2] = 0; res[3] = 0; res[4] = 0; res[5] = 0
    tested = 0
    for L in range(L0, Lmax + 1):
        npat = 1 if L <= 2 else (1 << (L - 2))
        npass = 0
        for p in range(p_lo, p_hi + 1):
            if p + L > nbits:
                break
            for m in range(npat):
                bits[p] ^= 1
                if L >= 2:
                    bits[p + L - 1] ^= 1
                    for i in range(1, L - 1):
                        if (m >> (i - 1)) & 1:
                            bits[p + i] ^= 1
                ok = _check_rows(bits, nbits, PAR, g_from, g_to, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols,
                                 mvalid, mtref, mcrc, st, W, out, dummy) >= 0
                bits[p] ^= 1
                if L >= 2:
                    bits[p + L - 1] ^= 1
                    for i in range(1, L - 1):
                        if (m >> (i - 1)) & 1:
                            bits[p + i] ^= 1
                tested += 1
                if ok:
                    if npass == 0:
                        res[0] = L; res[1] = p; res[2] = m
                    npass += 1
                if tested >= max_hyp:
                    res[3] = npass; res[4] = tested; res[5] = 1
                    return
        if npass > 0:
            res[3] = npass; res[4] = tested
            return
    res[4] = tested


def flips_of(L, p, m):
    """Absolute bit positions flipped by hypothesis (L, p, pattern m)."""
    pos = [p]
    if L >= 2:
        pos.append(p + L - 1)
        pos += [p + i for i in range(1, L - 1) if (m >> (i - 1)) & 1]
    return pos


# --------------------------------------------------------------------------------------------- Step 6: joint two-error search
@njit(cache=True)
def _toggle(bits, L, p, m):
    """XOR the bits of hypothesis (L, p, pattern m) (calling it twice restores the stream)."""
    bits[p] ^= 1
    if L >= 2:
        bits[p + L - 1] ^= 1
        for i in range(1, L - 1):
            if (m >> (i - 1)) & 1:
                bits[p + i] ^= 1


@njit(cache=True)
def rows_cost(bits, nbits, PAR, g_from, g_to, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid, mtref, mcrc):
    """Total cost of rows g_from..g_to (or -1 if one of them does not validate). Used for the reference cost of verified rows."""
    st = np.zeros(3, dtype=np.int64)
    W = np.zeros(3 + PAR[P_P], dtype=np.int64)
    out = np.zeros(5, dtype=np.int64)
    dummy = np.zeros((1, 1, 1), dtype=np.int64)
    return _check_rows(bits, nbits, PAR, g_from, g_to, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid, mtref,
                       mcrc, st, W, out, dummy)


@njit(cache=True)
def search_joint(mode, bits, nbits, PAR, g_f, g_chk, p_lo, p_hi, p2_hi, L1max, L2max, max_hyp, cp_pos, cp_sig, cp_gam, cp_W,
                 recon, dcen, ref_cols, mvalid, mtref, mcrc, cand, res):
    """Two-cluster hypotheses for the case in which the single-cluster search found nothing (two errors close together).
    mode 0 'adjacent rows': error 1 (any burst length <= L1max) validates row g_f on its own; error 2 (length <= L2max) lies in the
        next row; rows g_f..g_chk must validate with both.
    mode 1 'same row': two clusters of length <= L1max / L2max (first/last bit flipped, interior patterns) with starts
        p1 in [p_lo, p_hi], p1 + L1 <= p2 <= p2_hi; rows g_f..g_chk must validate with both.
    Every passing hypothesis is stored in cand[k] = [L1, p1, m1, L2, p2, m2, cost, mode] (first len(cand) only).
    res = [number passing, number tested, budget_exhausted]."""
    P = PAR[P_P]
    st = np.zeros(3, dtype=np.int64)
    W = np.zeros(3 + P, dtype=np.int64)
    out = np.zeros(5, dtype=np.int64)
    dummy = np.zeros((1, 1, 1), dtype=np.int64)
    res[0] = 0; res[1] = 0; res[2] = 0
    tested = 0
    K = cand.shape[0]
    for L1 in range(1, L1max + 1):
        npat1 = 1 if L1 <= 2 else (1 << (L1 - 2))
        for p1 in range(p_lo, p_hi + 1):
            if p1 + L1 > nbits:
                break
            for m1 in range(npat1):
                _toggle(bits, L1, p1, m1)
                if mode == 0:
                    c1 = _check_rows(bits, nbits, PAR, g_f, g_f, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen, ref_cols, mvalid,
                                     mtref, mcrc, st, W, out, dummy)
                    tested += 1
                    if c1 >= 0:
                        start2 = st[0]
                        lo2 = start2 if start2 > p1 + L1 else p1 + L1
                        hi2 = start2 + 2 * (start2 - cp_pos[g_f]) + 64
                        if hi2 > nbits - 1:
                            hi2 = nbits - 1
                        for L2 in range(1, L2max + 1):
                            npat2 = 1 if L2 <= 2 else (1 << (L2 - 2))
                            for p2 in range(lo2, hi2 + 1):
                                if p2 + L2 > nbits:
                                    break
                                for m2 in range(npat2):
                                    _toggle(bits, L2, p2, m2)
                                    c = _check_rows(bits, nbits, PAR, g_f, g_chk, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen,
                                                    ref_cols, mvalid, mtref, mcrc, st, W, out, dummy)
                                    _toggle(bits, L2, p2, m2)
                                    tested += 1
                                    if c >= 0:
                                        if res[0] < K:
                                            cand[res[0], 0] = L1; cand[res[0], 1] = p1; cand[res[0], 2] = m1
                                            cand[res[0], 3] = L2; cand[res[0], 4] = p2; cand[res[0], 5] = m2
                                            cand[res[0], 6] = c; cand[res[0], 7] = 0
                                        res[0] += 1
                    if tested >= max_hyp:
                        _toggle(bits, L1, p1, m1)
                        res[1] = tested; res[2] = 1
                        return
                else:
                    for L2 in range(1, L2max + 1):
                        npat2 = 1 if L2 <= 2 else (1 << (L2 - 2))
                        for p2 in range(p1 + L1, p2_hi + 1):
                            if p2 + L2 > nbits:
                                break
                            for m2 in range(npat2):
                                _toggle(bits, L2, p2, m2)
                                c = _check_rows(bits, nbits, PAR, g_f, g_chk, cp_pos, cp_sig, cp_gam, cp_W, recon, dcen,
                                                ref_cols, mvalid, mtref, mcrc, st, W, out, dummy)
                                _toggle(bits, L2, p2, m2)
                                tested += 1
                                if c >= 0:
                                    if res[0] < K:
                                        cand[res[0], 0] = L1; cand[res[0], 1] = p1; cand[res[0], 2] = m1
                                        cand[res[0], 3] = L2; cand[res[0], 4] = p2; cand[res[0], 5] = m2
                                        cand[res[0], 6] = c; cand[res[0], 7] = 1
                                    res[0] += 1
                        if tested >= max_hyp:
                            _toggle(bits, L1, p1, m1)
                            res[1] = tested; res[2] = 1
                            return
                _toggle(bits, L1, p1, m1)
    res[1] = tested


# --------------------------------------------------------------------------------------------- diagonal-major decoding
# The entropy decoder needs no predictor state (the code of a sample depends only on the accumulator and the counter, which are
# driven by the previous mapped indices), so the stream can be parsed once into an array of mapped indices; the predictor then
# reconstructs the samples from this array in ANY order that respects its dependencies. With a static weight vector (every weight
# increment zero) the result does not depend on the order; with adaptive weights it does (see weight_activity).
@njit(cache=True)
def weight_activity(bits, nbits, PAR):
    """Decode the whole stream and return the number of non-zero weight increments (0 <=> the weights are static)."""
    NZ = PAR[P_NZ]; NY = PAR[P_NY]; P = PAR[P_P]
    recon = np.zeros((NZ, NY, PAR[P_NX]), dtype=np.int64)
    dcen = np.zeros(recon.shape, dtype=np.int64)
    W = np.zeros(3 + P, dtype=np.int64)
    st = np.zeros(3, dtype=np.int64)
    out = np.zeros(5, dtype=np.int64)
    dummy = np.zeros((1, 1, 1), dtype=np.int64)
    total = 0
    for z in range(NZ):
        for y in range(NY):
            status = row_kernel(1, z, y, dummy, recon, dcen, W, st, bits, nbits, PAR, -1, -1, out)
            total += out[4]
            if status != 0:
                return total
    return total


@njit(cache=True)
def entropy_decode(bits, nbits, PAR, delta, pos):
    """Parse the stream into mapped indices delta[z, y, x] (BSQ order). pos[n] = first bit of sample n (n = (z*NY + y)*NX + x),
    pos[count] = end of the last decoded sample. Returns the number of samples decoded (stops when the stream is exhausted)."""
    NZ = PAR[P_NZ]; NY = PAR[P_NY]; NX = PAR[P_NX]
    D = PAR[P_D]; g0 = PAR[P_G0]; gs = PAR[P_GS]; kpp = PAR[P_KPP]; umax = PAR[P_UMAX]
    p = 0
    n = 0
    sigma_acc = 0
    gamma = 0
    for z in range(NZ):
        for y in range(NY):
            for x in range(NX):
                t = y * NX + x
                pos[n] = p
                if t == 0:
                    gamma = 1 << g0
                    sigma_acc = ((3 * (1 << (kpp + 6)) - 49) * gamma) >> 7
                    if p + D > nbits:
                        return n
                    d = 0
                    for i in range(D):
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
                        if p >= nbits:
                            return n
                        b = bits[p]
                        p += 1
                        if b == 1:
                            break
                        u += 1
                    nread = D if escaped else k
                    if p + nread > nbits:
                        return n
                    low = 0
                    for i in range(nread):
                        low = (low << 1) | bits[p]
                        p += 1
                    d = low if escaped else ((u << k) | low)
                    if gamma < (1 << gs) - 1:
                        sigma_acc += d
                        gamma += 1
                    else:
                        sigma_acc = (sigma_acc + d + 1) >> 1
                        gamma = (gamma + 1) >> 1
                delta[z, y, x] = d
                n += 1
    pos[n] = p
    return n


@njit(cache=True)
def diag_band(z, delta, recon, dcen, PAR):
    """Reconstruct band z from mapped indices in DIAGONAL-MAJOR order (anti-diagonal d = y + x increasing; within a diagonal y
    increasing, which respects the neighbour (y-1, x+1) of the wide local sum) with a STATIC weight vector (the initial weights).
    Bands < z must already be in recon / dcen. Returns the number of samples whose reconstruction had to be clipped (invalid)."""
    NY = PAR[P_NY]; NX = PAR[P_NX]
    Om = PAR[P_OM]; P = PAR[P_P]
    smin = PAR[P_SMIN]; smax = PAR[P_SMAX]; smid = PAR[P_SMID]
    Pst = z if z < P else P
    Cn = 3 + Pst
    modmask = (1 << PAR[P_R]) - 1
    half = 1 << (PAR[P_R] - 1)
    hi_lo = (1 << (Om + 2)) * smin
    hi_hi = (1 << (Om + 2)) * smax + (1 << (Om + 1))
    W = np.zeros(3 + P, dtype=np.int64)
    if Pst >= 1:
        W[3] = 7 << (Om - 3)
        for i in range(2, Pst + 1):
            W[2 + i] = W[1 + i] >> 3
    U = np.zeros(3 + P, dtype=np.int64)
    invalid = 0
    for d in range(NY + NX - 1):
        y0 = d - NX + 1
        if y0 < 0:
            y0 = 0
        y1 = d if d < NY - 1 else NY - 1
        for y in range(y0, y1 + 1):
            x = d - y
            t = y * NX + x
            sigma = 0
            if t == 0:
                if P > 0 and z > 0:
                    sbreve = 2 * recon[z - 1, 0, 0]
                else:
                    sbreve = 2 * smid
            else:
                if y == 0:
                    sigma = 4 * recon[z, 0, x - 1]
                elif x == 0:
                    sigma = 2 * (recon[z, y - 1, 0] + recon[z, y - 1, 1])
                elif x == NX - 1:
                    sigma = recon[z, y, x - 1] + recon[z, y - 1, x - 1] + 2 * recon[z, y - 1, x]
                else:
                    sigma = recon[z, y, x - 1] + recon[z, y - 1, x - 1] + recon[z, y - 1, x] + recon[z, y - 1, x + 1]
                if y == 0:
                    U[0] = 0; U[1] = 0; U[2] = 0
                else:
                    U[0] = 4 * recon[z, y - 1, x] - sigma
                    if x > 0:
                        U[1] = 4 * recon[z, y, x - 1] - sigma
                        U[2] = 4 * recon[z, y - 1, x - 1] - sigma
                    else:
                        U[1] = 4 * recon[z, y - 1, x] - sigma
                        U[2] = 4 * recon[z, y - 1, x] - sigma
                for i in range(1, Pst + 1):
                    U[2 + i] = dcen[z - i, y, x]
                dhat = 0
                for i in range(Cn):
                    dhat += W[i] * U[i]
                arg = dhat + (1 << Om) * (sigma - 4 * smid)
                m = ((arg + half) & modmask) - half
                stilde = m + (1 << (Om + 2)) * smid + (1 << (Om + 1))
                if stilde < hi_lo:
                    stilde = hi_lo
                elif stilde > hi_hi:
                    stilde = hi_hi
                sbreve = stilde >> (Om + 1)
            shat = sbreve >> 1
            theta = min(shat - smin, smax - shat)
            dl = delta[z, y, x]
            if dl > 2 * theta:
                aq = dl - theta
                q = aq if (shat - smin) <= (smax - shat) else -aq
            elif (dl & 1) == 0:
                aq = dl >> 1
                q = aq if (sbreve & 1) == 0 else -aq
            else:
                aq = (dl + 1) >> 1
                q = -aq if (sbreve & 1) == 0 else aq
            s = shat + q
            if s < smin:
                s = smin
                invalid += 1
            elif s > smax:
                s = smax
                invalid += 1
            recon[z, y, x] = s
            dcen[z, y, x] = 0 if t == 0 else 4 * s - sigma
    return invalid



@njit(cache=True)
def row_crcs(delta, PAR, out):
    """CRC-16 of the mapped indices of every row (global row g = z*NY + y), as used in the metadata records."""
    NZ = PAR[P_NZ]; NY = PAR[P_NY]; NX = PAR[P_NX]; D = PAR[P_D]
    for z in range(NZ):
        for y in range(NY):
            crc = (1 << PAR[P_CRCW]) - 1
            for x in range(NX):
                crc = crc_update(crc, delta[z, y, x], D, PAR[P_CRCW], PAR[P_CRCPOLY])
            out[z * NY + y] = crc
