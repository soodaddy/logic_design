"""DRAM co-verify: fab-manufacturability budgets for assumptions A-D (all inputs are labelled estimates).

 A1. In-vacuo MMSE station time per wafer (4 azimuth x 2 AOI + SR, 9 sites) -> WPH.
 A2. Wafer temperature after ISSG cooldown -> Si index shift vs the SOD dn the model tries to resolve.
 A3. IPE charge injected by DUV lamp light on bare gate oxide (order of magnitude).
 B1. Neutral transmission (Clausing-type) to the bottom of a 1D slot vs a 2D-confined STI pocket of the same depth.
 B2. Bias transmitted to H_fin through a soft Bayesian prior carrying a target-to-device offset (TDO).
 C1. Native-oxide regrowth during queue time -> real W_Si consumption and shell-thickness alias.
 D1. SXR photon budget per site vs 30 WPH.
Run: .venv/bin/python co-verify/calc/dram_fab_budget.py
"""
import math

print("A1. In-vacuo MMSE station (estimates)")
for label, t_cfg, t_rot, t_aoi, t_move, t_sr, t_wafer in (
    ("optimistic", 0.5, 0.5, 0.5, 1.0, 0.3, 15.0),
    ("typical", 1.5, 0.8, 1.0, 1.5, 0.5, 20.0),
    ("conservative", 3.0, 1.2, 2.0, 2.0, 1.0, 30.0),
):
    per_site = 8 * t_cfg + 4 * t_rot + t_aoi + t_move + t_sr
    per_wafer = 9 * per_site + t_wafer
    print(f"   {label:12s}: {per_site:5.1f} s/site, {per_wafer:5.0f} s/wafer -> {3600/per_wafer:5.1f} WPH (metrology station alone)")
print("   ISSG RTP chamber cycle 60-120 s/wafer (estimate) -> 30-60 WPH per chamber")

print("\nA2. Wafer temperature offset at the in-vacuo port")
for dndT, lab in ((1.8e-4, "1550 nm literature"), (3.5e-4, "visible, estimate")):
    for dT in (10, 25, 50):
        print(f"   dn/dT {dndT:.1e} ({lab}): dT {dT:2d} K -> dn(Si) {dndT*dT:.4f}")
print("   compare: proposal's STI SOD dn(z) nuisance 0.010-0.020")

print("\nA3. IPE injected charge from DUV (lambda<292 nm) metrology light on bare GOX (order of magnitude, estimates)")
area = (30e-4) ** 2  # cm2
for P_uW in (1, 10):
    for t in (5, 20):
        for Y in (1e-5, 1e-4, 1e-3):
            E = P_uW * 1e-6 * t
            ph = E / (5.0 * 1.602e-19)
            Qc = ph * Y * 1.602e-19 / area
            if Y == 1e-4 or (P_uW == 10 and t == 20 and Y == 1e-3):
                print(f"   P {P_uW:2d} uW (200-290 nm on spot), t {t:2d} s, yield {Y:.0e}: {Qc:.1e} C/cm2")
print("   compare: Q_bd of 4-6 nm SiO2 ~ 1-100 C/cm2 (literature order); affected area = 9 spots x 7e-4 mm2")

print("\nB1. Clausing-type transmission to depth L (Dushman/Clausing approximations)")
def k_tube(L, d):            # circular/square-ish hole, Dushman
    return 1 / (1 + 3 * L / (4 * d))
def k_slit(L, w):            # infinitely long slit, Clausing approximation (L >> w): ~ (w/L) ln(L/w) + w/L
    x = L / w
    return (1 + math.log(x)) / x if x > 1 else 1 / (1 + 0.5 * x)
for L, w, gap in ((142, 12.2, 20), (134, 10.8, 18), (126, 9.5, 16)):
    # in-cell STI pocket: rectangle CD (x) by STI gap (y); hydraulic diameter 2ab/(a+b)
    dh = 2 * w * gap / (w + gap)
    kp = k_tube(L, dh)
    ks = k_slit(L, w)
    print(f"   depth {L} CD {w} gap {gap}: slot K={ks:.3f}, pocket K={kp:.3f} -> ratio {ks/kp:.2f}")
print("   If the last H_fin of the STI etch were neutral-limited, a ratio 1.3-1.8 would shift H_fin by several nm;")
print("   even a 5% depth-rate difference on a 1D box = ", ", ".join(f"{0.05*d:.1f}" for d in (142, 134, 126)), "nm in D_sti (1a/1b/1c)")

print("\nB2. Bias transmitted from a soft prior with TDO b (1D, Gaussian): bias_post = b * s_d^2/(s_d^2+s_p^2)")
for b in (1.0, 2.0):
    for s_d in (0.5, 1.0, 2.0):     # data-only 1-sigma along the weak (correlated) direction
        for s_p in (0.3, 0.5):
            f = s_d**2 / (s_d**2 + s_p**2)
            print(f"   TDO {b} nm, sigma_data {s_d}, sigma_prior {s_p}: bias {b*f:.2f} nm ({100*f:.0f}% transmitted), "
                  f"reported 3sig {3/math.sqrt(1/s_d**2+1/s_p**2):.2f}")
print("   -> the Schur-complement CRLB shrinks while the bias grows: the prior is assumed unbiased.")

print("\nC1. Native oxide regrowth during etch->metrology queue (estimates: 0.3-1.0 nm in hours-days in clean-room air)")
for tn in (0.3, 0.5, 1.0):
    print(f"   t_native {tn}: Si consumed/side {0.44*tn:.2f}, W_Si change {0.88*tn:.2f} nm; shell thickness change {tn:.1f} nm")
print("   lot-to-lot queue spread of 0.2-0.4 nm native oxide -> W_Si 0.18-0.35 nm (vs TMU 0.30/0.20/0.15)")

print("\nD1. SXR photon budget (estimates)")
for E_eV, flux in ((100, 1e11), (100, 1e10), (100, 1e9), (543, 1e8), (543, 1e7)):
    for eff, need in ((1e-3, 1e6), (1e-2, 1e6)):
        t_cond = need / (flux * 0.1 * eff)   # 10% beamline/optics efficiency, diffraction efficiency eff
        n_cond = 20
        t_site = n_cond * t_cond
        wph = 3600 / (9 * t_site + 30)
        print(f"   {E_eV} eV, source {flux:.0e} ph/s, optics 10%, diffr. eff {eff:.0e}, {need:.0e} counts/order, 20 conditions:"
              f" {t_site:8.1f} s/site -> {wph:6.2f} WPH (9 sites)")
print("   1e6 counts/order = 1e-3 relative shot-noise precision per order; 30 WPH needs <= ~10 s/site for 9 sites")
