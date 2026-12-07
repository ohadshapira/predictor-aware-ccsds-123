"""Image-quality / spectral metrics (reviewer R1-3) and recovery metrics.

peak value for PSNR / SSIM = 2^D - 1 (full dynamic range of the sensor word) unless stated otherwise;
PSNR = +inf and SSIM = 1, SAM = 0 for identical cubes (lossless recovery).
SAM: spectral angle (degrees) between the original and the received spectrum of each pixel, averaged over pixels
(pixels whose received spectrum is all zero get 90 degrees).
SSIM: mean over bands of the structural similarity (skimage, 7x7 uniform window, data_range = peak).
"""
import numpy as np
from skimage.metrics import structural_similarity


def mse(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


def psnr(a, b, peak):
    e = mse(a, b)
    return float('inf') if e == 0 else float(10.0 * np.log10(peak * peak / e))


def ssim_bands(a, b, peak):
    """a, b: (NZ, NY, NX). Mean SSIM over bands."""
    if np.array_equal(a, b):
        return 1.0
    vals = [structural_similarity(a[z].astype(np.float64), b[z].astype(np.float64), data_range=float(peak))
            for z in range(a.shape[0])]
    return float(np.mean(vals))


def sam_degrees(a, b):
    """Mean spectral angle (degrees) over pixels; spectra are the NZ-vectors at each (y, x)."""
    A = a.reshape(a.shape[0], -1).astype(np.float64)
    B = b.reshape(b.shape[0], -1).astype(np.float64)
    na, nb = np.linalg.norm(A, axis=0), np.linalg.norm(B, axis=0)
    dot = np.sum(A * B, axis=0)
    ok = (na > 0) & (nb > 0)
    ang = np.zeros_like(na)
    # numerically stable angle: 2*atan2(|u-v|, |u+v|) with unit vectors u, v (exactly 0 for identical spectra,
    # unlike arccos(dot/(|a||b|)) which has ~1e-7 degree noise near 0)
    u = A[:, ok] / na[ok]
    v = B[:, ok] / nb[ok]
    ang[ok] = np.degrees(2.0 * np.arctan2(np.linalg.norm(u - v, axis=0), np.linalg.norm(u + v, axis=0)))
    ang[~ok & ~((na == 0) & (nb == 0))] = 90.0
    return float(np.mean(ang))


def quality_xyz(original_xyz, received_xyz, D=16):
    """quality() for cubes indexed [x, y, z], the axis order used by the legacy edac_pipeline.py."""
    return quality(np.transpose(original_xyz, (2, 1, 0)).astype(np.int64),
                   np.transpose(received_xyz, (2, 1, 0)).astype(np.int64), D)


def quality(original, received, D):
    peak = (1 << D) - 1
    rec = np.clip(received, 0, peak)
    return {'psnr_db': psnr(original, rec, peak), 'ssim': ssim_bands(original, rec, peak), 'sam_deg': sam_degrees(original, rec),
            'pixels_wrong': int(np.sum(original != rec)), 'frac_wrong': float(np.mean(original != rec))}
