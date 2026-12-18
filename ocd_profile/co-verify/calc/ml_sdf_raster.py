"""SDF -> RCWA-input rasterisation: does a continuous SDF give sub-voxel differentiability?  (co-verify, ML)

A 26.6 deg (arctan 1/2) tilted Si fin (strip of width W, measured perpendicular to its axis) in a periodic
2D cell (Lx, Ly) = (2a, a) so that the strip wraps exactly.  The RCWA input of one slice is the set of
low-order Fourier coefficients c_pq of the Si indicator.  We compare, for the same SDF phi(x; W):

  analytic   exact FT of the strip (continuous truth)
  hard       phi < 0 sampled at voxel centres (binary voxel; what "SDF -> occupancy grid" does by default)
  sigmoid    sigma(-phi/eps) at voxel centres (typical neural-SDF soft occupancy), eps = 0.1, 0.25, 0.5 nm
  area       exact area fraction per voxel (supersampled 32x32), then the staircase FT
             (our project path: anti-aliased voxel fractions + exact staircase Fourier coefficients, SPEC v1.2/G4)

for voxel sizes h = 1.0 and 1.5 nm (dossier C2) and W swept by 0.01 nm over 1.5 nm around W_Si(1a) = 10.8 nm.

Reported: fraction of 0.05 nm steps with exactly zero change of all |p|,|q|<=3 coefficients; the
equivalent-width error (coefficient error / analytic dc/dW) = staircase/blur bias in nm; the spread of the
local derivative dc/dW relative to the analytic one (gradient fidelity for LM / MAP).

Run: .venv/bin/python co-verify/calc/ml_sdf_raster.py      (~20 s)
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_sdf_raster.out.json")
A = 28.0                       # 1a WL pitch [nm]
LX, LY = 2 * A, A              # strip direction (2,1) wraps exactly
TH = np.arctan2(1.0, 2.0)      # 26.565 deg
NRM = np.array([-np.sin(TH), np.cos(TH)])   # unit normal of the strip
ORDERS = [(p, q) for p in range(-3, 4) for q in range(-3, 4)]   # incl. DC (0,0) = area fraction (EMT term)


def phi(x, y, W):
    """signed distance to a periodic strip (negative inside), centre line through the cell centre."""
    d = (x - LX / 2) * NRM[0] + (y - LY / 2) * NRM[1]
    period = LX * LY / np.hypot(LX, LY)            # perpendicular period of the wrapped strip family
    d = (d + period / 2) % period - period / 2
    return np.abs(d) - W / 2


def analytic(W):
    """exact Fourier coefficients of the strip indicator, c_pq = (1/A) int f exp(-i k.r)."""
    out = {}
    period = LX * LY / np.hypot(LX, LY)
    for p, q in ORDERS:
        k = np.array([2 * np.pi * p / LX, 2 * np.pi * q / LY])
        if p == 0 and q == 0:
            out[(p, q)] = W / period + 0j
            continue
        kn = k @ NRM
        kt = k - kn * NRM
        if np.linalg.norm(kt) > 1e-9:               # strip is uniform along its axis -> only k || normal survives
            out[(p, q)] = 0.0
            continue
        m = kn * period / (2 * np.pi)                # harmonic index along the normal
        if abs(m - round(m)) > 1e-6:
            out[(p, q)] = 0.0
            continue
        c0 = np.array([LX / 2, LY / 2])
        out[(p, q)] = (W / period) * np.sinc(kn * W / (2 * np.pi)) * np.exp(-1j * (k @ c0))
    return out


def staircase_fc(frac, h):
    """exact Fourier coefficients of a piecewise-constant voxel map (DFT x sinc x half-voxel phase)."""
    ny, nx = frac.shape
    F = np.fft.fft2(frac) / (nx * ny)
    out = {}
    for p, q in ORDERS:
        s = np.sinc(p / nx) * np.sinc(q / ny) * np.exp(-1j * np.pi * (p / nx + q / ny))
        out[(p, q)] = F[q % ny, p % nx] * s
    return out


def _signed(x, y):
    d = (x - LX / 2) * NRM[0] + (y - LY / 2) * NRM[1]
    period = LX * LY / np.hypot(LX, LY)
    d = (d + period / 2) % period - period / 2
    return np.where(d == 0, 1.0, d)


def _cdf(s, a, b):
    """CDF of U(-a/2,a/2) + U(-b/2,b/2), a <= b: fraction of a voxel on the side n.r < s of an edge."""
    s = np.asarray(s, np.float64)
    lo, mid, hi = -(a + b) / 2, (b - a) / 2, (a + b) / 2
    out = np.where(s <= lo, 0.0, 0.0)
    out = np.where((s > lo) & (s <= -mid), (s - lo) ** 2 / (2 * a * b), out)
    out = np.where((s > -mid) & (s <= mid), (s + b / 2) / b, out)
    out = np.where((s > mid) & (s < hi), 1 - (hi - s) ** 2 / (2 * a * b), out)
    return np.where(s >= hi, 1.0, out)


def raster(W, h, mode, eps=None, ss=32):
    nx, ny = int(round(LX / h)), int(round(LY / h))
    hx, hy = LX / nx, LY / ny
    if mode == "area":          # exact coverage of each rectangle voxel by the strip (closed form, no sampling)
        X, Y = np.meshgrid((np.arange(nx) + 0.5) * hx, (np.arange(ny) + 0.5) * hy)
        dc = phi(X, Y, 0.0) * np.sign(_signed(X, Y))          # signed wrapped centre distance
        a, b = sorted((hx * abs(NRM[0]), hy * abs(NRM[1])))
        frac = _cdf(W / 2 - dc, a, b) - _cdf(-W / 2 - dc, a, b)
    else:
        X, Y = np.meshgrid((np.arange(nx) + 0.5) * hx, (np.arange(ny) + 0.5) * hy)
        P = phi(X, Y, W)
        frac = (P < 0).astype(np.float64) if mode == "hard" else 1.0 / (1.0 + np.exp(P / eps))
    return staircase_fc(frac, h)


def vec(d):
    return np.array([d[o] for o in ORDERS])


def main():
    Ws = 10.8 + np.arange(0, 151) * 0.01       # 0.01 nm sweep over 1.5 nm
    an = np.array([vec(analytic(W)) for W in Ws])
    dan = np.gradient(an, Ws, axis=0)           # analytic dc/dW, all orders
    g2 = np.sum(np.abs(dan) ** 2, axis=1)
    i_dc = ORDERS.index((0, 0))
    i_1 = ORDERS.index((1, -1))
    res = {"geometry": {"cell_nm": [LX, LY], "tilt_deg": float(np.degrees(TH)), "W_nm": [10.8, 12.3],
                        "perp_period_nm": LX * LY / float(np.hypot(LX, LY)), "orders": "|p|,|q|<=3 incl. DC",
                        "note": "equivalent width = LSQ projection of coefficient error on analytic dc/dW (all orders equally weighted)"},
           "cases": {}}
    modes = [("hard", None), ("sigmoid", 0.1), ("sigmoid", 0.25), ("sigmoid", 0.5), ("area", None)]
    for h in (1.0, 1.5):
        for mode, eps in modes:
            C = np.array([vec(raster(W, h, mode, eps, 24)) for W in Ws])
            step5 = C[5::5] - C[:-5:5]           # 0.05 nm steps
            zero = np.all(np.abs(step5) < 1e-14, axis=1).mean()
            dW_eq = np.real(np.sum(np.conj(dan) * (C - an), axis=1)) / g2
            fd = (C[5::5] - C[:-5:5]) / 0.05
            gfd = np.real(np.sum(np.conj(dan[5::5]) * fd, axis=1)) / g2[5::5]     # FD gradient / analytic (projected)
            gdc = np.real(fd[:, i_dc]) / np.real(dan[5::5, i_dc])
            key = f"h{h}_{mode}" + (f"_eps{eps}" if eps else "")
            res["cases"][key] = {
                "frac_zero_change_0p05nm_steps": round(float(zero), 3),
                "equiv_width_error_nm": {"mean": round(float(dW_eq.mean()), 4), "max_abs": round(float(np.abs(dW_eq).max()), 4),
                                         "peak_to_peak": round(float(np.ptp(dW_eq)), 4)},
                "dc_area_fraction_error_equiv_nm_max": round(float(np.abs(np.real(C[:, i_dc] - an[:, i_dc]) / np.real(dan[:, i_dc])).max()), 4),
                "order1_rel_error_max": round(float(np.abs(C[:, i_1] - an[:, i_1]).max() / np.abs(an[:, i_1]).mean()), 4),
                "fd_gradient_0p05nm_over_analytic": {"min": round(float(gfd.min()), 3), "max": round(float(gfd.max()), 3),
                                                      "std": round(float(gfd.std()), 3)},
                "fd_gradient_DC_over_analytic": {"min": round(float(gdc.min()), 3), "max": round(float(gdc.max()), 3)},
            }
            print(key, res["cases"][key])
    # distance quantisation of voxel centres for the 26.6 deg wall on a commensurate Cartesian grid
    for h in (1.0, 1.5):
        nx, ny = int(round(LX / h)), int(round(LY / h))
        X, Y = np.meshgrid((np.arange(nx) + 0.5) * LX / nx, (np.arange(ny) + 0.5) * LY / ny)
        d = np.sort(np.unique(np.round(np.abs(phi(X, Y, 0.0)).ravel(), 9)))
        res[f"h{h}_centre_distance_levels"] = {"n_levels_in_period": int(d.size),
                                               "median_spacing_nm": round(float(np.median(np.diff(d))), 4),
                                               "max_spacing_nm": round(float(np.diff(d).max()), 4)}
        print(h, res[f"h{h}_centre_distance_levels"])
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
