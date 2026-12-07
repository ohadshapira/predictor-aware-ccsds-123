"""Role of every bit of an error-free stream in its codeword (used by the analysis tools)."""
import numpy as np
from numba import njit

from . import codec as C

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
