"""Slow, literal, independent pure-Python implementation of the encoder (lossless, sample-adaptive, BSQ) used ONLY to cross-check
the numba codec bit for bit. It follows the Blue Book text equation by equation (names mirror the standard) and shares no code
with edac_v2.codec."""


def sgn_plus(x):
    return 1 if x >= 0 else -1


def encode_reference(cube, D=16, Omega=13, R=40, vmin=-1, vmax=3, t_inc=64, gamma0=1, gamma_star=6, Kpp=3, Umax=18, P=3):
    NZ, NY, NX = len(cube), len(cube[0]), len(cube[0][0])
    smin, smax, smid = 0, 2 ** D - 1, 2 ** (D - 1)
    wmin, wmax = -2 ** (Omega + 2), 2 ** (Omega + 2) - 1
    s = lambda z, y, x: cube[z][y][x]

    def sigma(z, y, x):                                                    # Eq.20 (wide, neighbour-oriented)
        if y == 0 and x > 0:
            return 4 * s(z, y, x - 1)
        if y > 0 and x == 0:
            return 2 * (s(z, y - 1, x) + s(z, y - 1, x + 1))
        if y > 0 and x == NX - 1:
            return s(z, y, x - 1) + s(z, y - 1, x - 1) + 2 * s(z, y - 1, x)
        return s(z, y, x - 1) + s(z, y - 1, x - 1) + s(z, y - 1, x) + s(z, y - 1, x + 1)

    def central(z, y, x):                                                  # Eq.24
        return 4 * s(z, y, x) - sigma(z, y, x)

    out = []

    def put(value, nbits):
        out.extend((value >> i) & 1 for i in range(nbits - 1, -1, -1))

    for z in range(NZ):
        Pz = min(z, P)
        # initial weights Eq.33-34
        W = [0, 0, 0] + [0] * Pz
        if Pz >= 1:
            W[3] = 7 * 2 ** Omega // 8
            for i in range(2, Pz + 1):
                W[2 + i] = W[1 + i] // 8
        Gamma = 2 ** gamma0
        Sigma = (3 * 2 ** (Kpp + 6) - 49) * Gamma // 2 ** 7               # Eq.58 (k' = k'' since k'' <= 30 - D)
        for y in range(NY):
            for x in range(NX):
                t = y * NX + x
                if t == 0:
                    sbreve = 2 * s(z - 1, 0, 0) if (P > 0 and z > 0) else 2 * smid          # Eq.38
                    U = None
                else:
                    sg = sigma(z, y, x)
                    if y == 0:
                        dN = dW = dNW = 0
                    else:
                        dN = 4 * s(z, y - 1, x) - sg
                        dW = 4 * s(z, y, x - 1) - sg if x > 0 else 4 * s(z, y - 1, x) - sg
                        dNW = 4 * s(z, y - 1, x - 1) - sg if x > 0 else 4 * s(z, y - 1, x) - sg
                    U = [dN, dW, dNW] + [central(z - i, y, x) for i in range(1, Pz + 1)]       # Eq.28
                    dhat = sum(w * u for w, u in zip(W, U))                                    # Eq.36
                    mod = lambda v: ((v + 2 ** (R - 1)) % 2 ** R) - 2 ** (R - 1)
                    stilde = mod(dhat + 2 ** Omega * (sg - 4 * smid)) + 2 ** (Omega + 2) * smid + 2 ** (Omega + 1)
                    stilde = max(2 ** (Omega + 2) * smin, min(stilde, 2 ** (Omega + 2) * smax + 2 ** (Omega + 1)))   # Eq.37
                    sbreve = stilde // 2 ** (Omega + 1)                                        # Eq.38
                shat = sbreve // 2                                                             # Eq.39
                q = s(z, y, x) - shat                                                          # Eq.40-42, m = 0
                theta = min(shat - smin, smax - shat)                                          # Eq.56
                if abs(q) > theta:                                                             # Eq.55
                    delta = abs(q) + theta
                elif 0 <= (-1) ** sbreve * q <= abs(q):
                    delta = 2 * abs(q)
                else:
                    delta = 2 * abs(q) - 1
                # ---- entropy coder 5.4.3.2
                if t == 0:
                    put(delta, D)
                else:
                    thr = Sigma + 49 * Gamma // 2 ** 7
                    if 2 * Gamma > thr:
                        k = 0
                    else:
                        k = max(i for i in range(0, D - 1) if Gamma * 2 ** i <= thr)           # Eq.62 (k <= D-2)
                    if delta // 2 ** k < Umax:
                        out.extend([0] * (delta // 2 ** k)); out.append(1); put(delta % 2 ** k, k)
                    else:
                        out.extend([0] * Umax); put(delta, D)
                    # statistics Eq.60-61 (they use delta(t) for the next sample)
                    if Gamma < 2 ** gamma_star - 1:
                        Sigma, Gamma = Sigma + delta, Gamma + 1
                    else:
                        Sigma, Gamma = (Sigma + delta + 1) // 2, (Gamma + 1) // 2
                    # ---- weight update Eq.49-54 (t > 0), varsigma = 0
                    e = 2 * s(z, y, x) - sbreve
                    rho = max(vmin, min(vmin + (t - NX) // t_inc, vmax)) + D - Omega           # Eq.50
                    for i in range(len(W)):
                        inc = (sgn_plus(e) * U[i] / 2.0 ** rho + 1) / 2                        # exact rational: floor((sgn*d*2^-rho + 1)/2)
                        from fractions import Fraction
                        inc = Fraction(sgn_plus(e) * U[i], 2 ** rho) if rho >= 0 else Fraction(sgn_plus(e) * U[i] * 2 ** (-rho))
                        inc = (inc + 1) / 2
                        W[i] = max(wmin, min(wmax, W[i] + (inc.numerator // inc.denominator)))
    return out
