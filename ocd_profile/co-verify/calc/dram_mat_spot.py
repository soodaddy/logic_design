"""DRAM co-verify: DRAM mat size vs OCD spot / step-scan / SXR grazing footprint.

Mat dimension along BL direction = N_rows (WLs) x WL pitch; along WL direction = N_cols (BLs) x BL pitch.
Row counts: DRAMScope (ISCA 2024, arXiv 2405.02499) measured DDR4 subarray heights 576-832 rows,
growing with scaling; 1024 added as upper case. Column counts 512/1024 (DRAMScope x4 MAT widths 512/1024).
Pitches: (i) proposal table (review_data.json), (ii) teardown-based estimate (dram_geometry_consistency.py (f)).
Spot: proposal 30 um, +-15 um step-scan; AOI 55/72 deg elongation 1/cos(AOI).
Run: .venv/bin/python co-verify/calc/dram_mat_spot.py
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = json.loads((ROOT / "co-verify/review_data.json").read_text())
tab = {n["node"][:2]: n for n in D["generation_scaling_6f2_bcat"]["nodes"]}

pitches = {
    "1a": {"table": (tab["1a"]["wl_pitch_nm"], tab["1a"]["bl_pitch_nm"]), "teardown_est": (38.1, 43.8)},
    "1b": {"table": (tab["1b"]["wl_pitch_nm"], tab["1b"]["bl_pitch_nm"]), "teardown_est": (34.7, 39.9)},
    "1c": {"table": (tab["1c"]["wl_pitch_nm"], tab["1c"]["bl_pitch_nm"]), "teardown_est": (31.6, 36.3)},
}
ROWS = (640, 832, 1024)
COLS = (512, 1024)
SPOT = 30.0   # um, proposal
SCAN = 15.0   # um, proposal +-15


def spill_fraction(Lx, Ly, d_spot, ex=1.0, dx=0.0, n=601):
    """Fraction of a uniform elliptical spot (diameter d_spot, elongated ex along x) outside a Lx*Ly mat
    centred at origin, spot centre shifted by dx along x."""
    a, b = d_spot * ex / 2, d_spot / 2
    xs = np.linspace(-a, a, n)
    ys = np.linspace(-b, b, n)
    X, Y = np.meshgrid(xs + dx, ys)
    inside_spot = ((X - dx) / a) ** 2 + (Y / b) ** 2 <= 1
    inside_mat = (np.abs(X) <= Lx / 2) & (np.abs(Y) <= Ly / 2)
    return 1 - (inside_spot & inside_mat).sum() / inside_spot.sum()


print("Mat sizes (um): along-BL (rows x WL pitch) x along-WL (cols x BL pitch)")
summary = {}
for node, pp in pitches.items():
    for src, (wl, bl) in pp.items():
        for nr in ROWS:
            for nc in COLS:
                Ly = nr * wl / 1000  # along BL direction
                Lx = nc * bl / 1000  # along WL direction
                # worst axis is the short one; scan along short axis
                Ls = min(Lx, Ly)
                need = SPOT + 2 * SCAN
                f0 = spill_fraction(Ls, max(Lx, Ly), SPOT)
                f15 = spill_fraction(Ls, max(Lx, Ly), SPOT, dx=SCAN)
                # AOI 72 deg, plane of incidence along the long axis (best case) / short axis (worst)
                f72_best = spill_fraction(max(Lx, Ly), Ls, SPOT, ex=1 / math.cos(math.radians(72)))
                f72_worst = spill_fraction(Ls, max(Lx, Ly), SPOT, ex=1 / math.cos(math.radians(72)))
                key = f"{node}/{src}/{nr}x{nc}"
                summary[key] = (Ly, Lx, f0, f15, f72_best, f72_worst)
                print(f"  {key:28s} {Ly:5.1f} x {Lx:5.1f}  need>={need:.0f}  spill: centre {100*f0:4.1f}%  "
                      f"+15um {100*f15:4.1f}%  AOI72 best {100*f72_best:4.1f}% worst {100*f72_worst:4.1f}%")

print("\nAOI footprint elongation 1/cos(AOI) for a 30 um spot:")
for aoi in (0, 55, 65, 72):
    print(f"  AOI {aoi:2d}: {SPOT/math.cos(math.radians(aoi)):6.1f} um")

print("\nSXR/EUV grazing-incidence footprint 1/sin(theta_g):")
for beam in (10.0, 30.0):
    s = "  ".join(f"{tg:>2d}deg:{beam/math.sin(math.radians(tg)):6.0f}" for tg in (2, 5, 10, 15, 20, 30))
    print(f"  beam {beam:4.0f} um -> {s} um")

print("\nCells in a 30 um spot (perfect-mat assumption) and cells spanned by 9 sites:")
for node, pp in pitches.items():
    wl, bl = pp["table"]
    cell = wl * bl * 1e-6  # um2
    n = math.pi * 15 ** 2 / cell
    print(f"  {node}: {n/1e3:.0f}k cells per spot (table pitch)")
