"""3D voxel representation of the contact-hole array (SPEC sections 1 and 2).

Conventions (binding, see SPEC.md):
  * material index 0=air, 1=Si, 2=SiO2, 3=Si3N4
  * frac[k, iy, ix, m]: material volume fraction, float32, sum over m == 1
  * k = 0 is the TOP slice [190, 185] nm, k = NZ-1 is [-5, -10] nm
  * voxel centre x = (ix + 0.5) * PX / NX (same for y); hole centred at (PX/2, PY/2)

Anti-aliasing
  * lateral: the ellipse/voxel overlap area is computed *analytically* (exact area of an
    ellipse inside an axis-aligned rectangle). This is the limit of infinite lateral
    sub-sampling, so it satisfies (and exceeds) the SPEC ">= 4x4" requirement and makes
    frac a continuous function of every diameter parameter.
  * vertical: each 5 nm slice is split into NSUB_Z (=10, i.e. 0.5 nm) sub-intervals.
    Inside every sub-interval the overlap length with each layer (air / Si3N4 / SiO2 /
    Si recess / Si bulk) is computed exactly, so film interfaces (t_ox, t_mask, d_rec)
    move continuously; the hole diameter of each layer portion is evaluated at that
    portion's midpoint (midpoint rule, error ~ D''*dz^2/24, negligible).
  * PX/2 lies on a voxel boundary (NX even), so one quadrant is computed and mirrored:
    x- and y-mirror symmetry is exact to the last bit.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- constants
MATERIALS = ("air", "Si", "SiO2", "Si3N4")
AIR, SI, SIO2, SIN = 0, 1, 2, 3
PX = 120.0
PY = 120.0
NX = 32
NY = 32
NZ = 40
DZ = 5.0
Z_TOP = 190.0
Z_BOT = Z_TOP - NZ * DZ  # -10.0
DXV = PX / NX  # 3.75 nm lateral voxel pitch
DYV = PY / NY
NSUB_Z = 10  # vertical sub-intervals per slice (>= 5 required by SPEC)

PARAM_NAMES = (
    "t_mask", "t_ox", "d_rec", "cd_top", "taper_r", "bow_amp", "bow_pos", "bow_w",
    "a2", "a3", "a4", "mask_dcd", "ell",
)
PARAM_LO = np.array([15.0, 80.0, 0.0, 45.0, 0.45, 0.0, 0.15, 0.12, -2.5, -2.5, -2.5, -6.0, 0.88])
PARAM_HI = np.array([35.0, 140.0, 8.0, 80.0, 1.00, 12.0, 0.60, 0.30, 2.5, 2.5, 2.5, 8.0, 1.12])
N_PARAMS = len(PARAM_NAMES)
# classic trapezoid OCD model: bow_amp = a2 = a3 = a4 = 0 fixed
CLASSIC_FREE = (0, 1, 2, 3, 4, 11, 12)
CLASSIC_FIXED = (5, 8, 9, 10)  # fixed to 0 in the classic model (6, 7 then irrelevant)

D_MIN = 8.0
D_MAX = PX - 12.0  # 108 nm

assert NX % 2 == 0 and NY % 2 == 0, "quadrant mirroring needs even NX, NY"
_QX, _QY = NX // 2, NY // 2


def z_edges() -> np.ndarray:
    """(NZ+1,) slice boundaries, descending: 190, 185, ..., -10."""
    return Z_TOP - DZ * np.arange(NZ + 1, dtype=np.float64)


def z_centers() -> np.ndarray:
    """(NZ,) slice centres, descending: 187.5, ..., -7.5."""
    return Z_TOP - DZ * (np.arange(NZ, dtype=np.float64) + 0.5)


def x_centers() -> np.ndarray:
    return (np.arange(NX) + 0.5) * DXV


def y_centers() -> np.ndarray:
    return (np.arange(NY) + 0.5) * DYV


# --------------------------------------------------------------------------- params
def sample_params(rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    """Uniform sample inside [PARAM_LO, PARAM_HI]. Returns (13,) or (n, 13).

    Physical-constraint correction: inside these ranges no correction is necessary --
    the oxide diameter is always within [12.75, 99.5] nm (so the [8, PX-12] clip is
    inactive), the mask hole within [39, 88] nm, Dy = ell*Dx <= ~111 nm < PY (holes never
    merge) and the stack top (<= 175 nm) is always below Z_TOP. The clip in
    `oxide_diameter` is kept as the safety net for out-of-range parameters.
    """
    shape = (N_PARAMS,) if n is None else (int(n), N_PARAMS)
    u = rng.random(shape)
    return PARAM_LO + (PARAM_HI - PARAM_LO) * u


def _as_params(params) -> np.ndarray:
    p = np.asarray(params, dtype=np.float64)
    if p.shape != (N_PARAMS,):
        raise ValueError(f"params must have shape ({N_PARAMS},), got {p.shape}")
    return p


def oxide_diameter(params, u) -> np.ndarray:
    """Dx in the oxide as a function of depth fraction u = (t_ox - z)/t_ox in [0, 1]."""
    p = _as_params(params)
    u = np.asarray(u, dtype=np.float64)
    cd_top, taper_r, bow_amp, bow_pos, bow_w, a2, a3, a4 = p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]
    cd_bot = cd_top * taper_r
    t = 2.0 * u - 1.0
    P2 = 0.5 * (3.0 * t**2 - 1.0)
    P3 = 0.5 * (5.0 * t**3 - 3.0 * t)
    P4 = (35.0 * t**4 - 30.0 * t**2 + 3.0) / 8.0
    d = (cd_top + (cd_bot - cd_top) * u
         + bow_amp * np.exp(-0.5 * ((u - bow_pos) / bow_w) ** 2)
         + a2 * P2 + a3 * P3 + a4 * P4)
    return np.clip(d, D_MIN, D_MAX)


def mask_diameter(params) -> float:
    p = _as_params(params)
    return float(np.clip(p[3] + p[11], D_MIN, D_MAX))


def recess_diameter(params) -> float:
    return float(oxide_diameter(params, 1.0))


def stack_top(params) -> float:
    p = _as_params(params)
    return float(p[1] + p[0])


def diameter_profile(params, z):
    """Analytic ground-truth hole diameters (Dx, Dy) at height(s) z [nm].

    t_ox < z <= t_ox+t_mask : mask hole (vertical), Dx = clip(cd_top + mask_dcd)
    0 <= z <= t_ox          : oxide profile Dx(u), u = (t_ox - z)/t_ox
    -d_rec <= z < 0         : recess, Dx = Dx(u=1)
    otherwise               : NaN (above the stack top the slice is all air; below the
                              recess bottom there is no hole)
    Dy = ell * Dx everywhere.
    """
    p = _as_params(params)
    t_mask, t_ox, d_rec, ell = p[0], p[1], p[2], p[12]
    z = np.asarray(z, dtype=np.float64)
    top = t_ox + t_mask
    u = np.clip((t_ox - z) / t_ox, 0.0, 1.0)
    dx = np.full(z.shape, np.nan)
    in_ox = (z >= 0.0) & (z <= t_ox)
    in_mask = (z > t_ox) & (z <= top)
    in_rec = (z < 0.0) & (z >= -d_rec) & (d_rec > 0)
    dx = np.where(in_ox, oxide_diameter(p, u), dx)
    dx = np.where(in_mask, mask_diameter(p), dx)
    dx = np.where(in_rec, recess_diameter(p), dx)
    return dx, ell * dx


# --------------------------------------------------------------------------- geometry
def _F(t):
    """Antiderivative of sqrt(1 - t^2) on [0, 1]."""
    return 0.5 * (t * np.sqrt(np.maximum(1.0 - t * t, 0.0)) + np.arcsin(t))


def _quarter_disc_area(X, Y):
    """Area of unit disc  ∩  [0, X] x [0, Y]  (X, Y >= 0), vectorized."""
    X = np.clip(X, 0.0, 1.0)
    Y = np.clip(Y, 0.0, 1.0)
    xc = np.sqrt(np.maximum(1.0 - Y * Y, 0.0))  # circle abscissa at height Y
    inside = X <= xc
    xcl = np.minimum(xc, X)
    return np.where(inside, X * Y, Y * xcl + _F(X) - _F(xcl))


_QXE = np.arange(_QX + 1) * DXV  # quadrant edges measured from the hole centre
_QYE = np.arange(_QY + 1) * DYV


def _hole_fraction_quadrant(a, b):
    """Exact area fraction of ellipse (semi-axes a along x, b along y) in each quadrant voxel.

    a, b: arrays of identical shape S (>0). Returns S + (QY, QX); index [jy, jx] counts
    voxels outward from the centre (jx = ix - NX/2 for the right half).
    """
    a = np.asarray(a, dtype=np.float64)[..., None, None]
    b = np.asarray(b, dtype=np.float64)[..., None, None]
    X = _QXE[None, :] / a  # (..., 1, QX+1)
    Y = _QYE[:, None] / b  # (..., QY+1, 1)
    G = a * b * _quarter_disc_area(X, Y)  # (..., QY+1, QX+1)
    cell = G[..., 1:, 1:] - G[..., :-1, 1:] - G[..., 1:, :-1] + G[..., :-1, :-1]
    return np.clip(cell / (DXV * DYV), 0.0, 1.0)


def _mirror_quadrant(q):
    """(..., QY, QX, M) quadrant -> (..., NY, NX, M) full cell with x and y mirror symmetry."""
    qx = np.concatenate([q[..., :, ::-1, :], q], axis=-2)
    return np.concatenate([qx[..., ::-1, :, :], qx], axis=-3)


def validate_params(params) -> np.ndarray:
    """Reject physically impossible / unrepresentable parameter vectors (SPEC v1.3 F3).

    Raises ValueError if any value is non-finite, d_rec < 0, d_rec > -Z_BOT (recess below the
    voxel grid), t_mask <= 0, t_ox <= 0, stack top t_ox + t_mask > Z_TOP, ell <= 0 or bow_w <= 0.
    Values outside PARAM_LO..HI but physically valid are accepted (diameters are clipped).
    """
    p = _as_params(params)
    if not np.all(np.isfinite(p)):
        raise ValueError(f"non-finite parameter(s): {p}")
    t_mask, t_ox, d_rec = p[0], p[1], p[2]
    errs = []
    if d_rec < 0:
        errs.append(f"d_rec={d_rec} < 0")
    if d_rec > -Z_BOT:
        errs.append(f"d_rec={d_rec} > {-Z_BOT} (recess below the voxel grid)")
    if t_mask <= 0:
        errs.append(f"t_mask={t_mask} <= 0")
    if t_ox <= 0:
        errs.append(f"t_ox={t_ox} <= 0")
    if t_ox + t_mask > Z_TOP:
        errs.append(f"stack top t_ox+t_mask={t_ox + t_mask} > Z_TOP={Z_TOP}")
    if p[12] <= 0:
        errs.append(f"ell={p[12]} <= 0")
    if p[7] <= 0:
        errs.append(f"bow_w={p[7]} <= 0")
    if errs:
        raise ValueError("invalid structure parameters: " + "; ".join(errs))
    return p


def voxelize(params, nsub_z: int = NSUB_Z) -> np.ndarray:
    """Material volume fractions (NZ, NY, NX, 4) float32 for one parameter vector.
    Raises ValueError for physically impossible parameters (see validate_params)."""
    p = validate_params(params)
    t_mask, t_ox, d_rec, ell = p[0], p[1], p[2], p[12]
    top = t_ox + t_mask
    nsub = NZ * nsub_z
    dzs = DZ / nsub_z
    zt = Z_TOP - dzs * np.arange(nsub)  # sub-interval tops
    zb = zt - dzs

    # layers, top -> bottom: air, Si3N4 (holed), SiO2 (holed), Si recess (holed), Si bulk
    big = 1e9
    lo = np.array([top, t_ox, 0.0, -d_rec, -big])
    hi = np.array([big, top, t_ox, 0.0, -d_rec])
    seg_hi = np.minimum(zt[:, None], hi[None, :])
    seg_lo = np.maximum(zb[:, None], lo[None, :])
    w = np.clip(seg_hi - seg_lo, 0.0, None) / dzs  # (nsub, 5)
    zmid = 0.5 * (seg_hi + seg_lo)

    # diameters of the three holed layers for every sub-interval
    d_ox = oxide_diameter(p, np.clip((t_ox - zmid[:, 2]) / t_ox, 0.0, 1.0))
    dxs = np.stack([np.full(nsub, mask_diameter(p)), d_ox, np.full(nsub, recess_diameter(p))], axis=1)
    H = _hole_fraction_quadrant(0.5 * dxs, 0.5 * ell * dxs)  # (nsub, 3, QY, QX)

    wm, wo, wr = w[:, 1, None, None], w[:, 2, None, None], w[:, 3, None, None]
    q = np.empty((nsub, _QY, _QX, 4))
    q[..., AIR] = w[:, 0, None, None] + wm * H[:, 0] + wo * H[:, 1] + wr * H[:, 2]
    q[..., SI] = w[:, 4, None, None] + wr * (1.0 - H[:, 2])
    q[..., SIO2] = wo * (1.0 - H[:, 1])
    q[..., SIN] = wm * (1.0 - H[:, 0])
    q = q.reshape(NZ, nsub_z, _QY, _QX, 4).mean(axis=1)
    q /= q.sum(axis=-1, keepdims=True)
    return _mirror_quadrant(q).astype(np.float32)


def voxelize_batch(params) -> np.ndarray:
    """(n, 13) -> (n, NZ, NY, NX, 4) float32."""
    P = np.atleast_2d(np.asarray(params, dtype=np.float64))
    return np.stack([voxelize(p) for p in P])


# --------------------------------------------------------------------------- extraction
_XC = x_centers() - 0.5 * PX
_YC = y_centers() - 0.5 * PY
_CORNERS = (np.array([0, 0, NY - 1, NY - 1]), np.array([0, NX - 1, 0, NX - 1]))
_CENTER = (np.array([NY // 2 - 1, NY // 2 - 1, NY // 2, NY // 2]),
           np.array([NX // 2 - 1, NX // 2, NX // 2 - 1, NX // 2]))
_XG, _YG = np.meshgrid(_XC, _YC)  # (NY, NX) voxel-centre offsets from the hole centre
_RG = np.hypot(_XG, _YG)
_NXG, _NYG = _XG / _RG, _YG / _RG  # radial unit vector (never r=0: centre on voxel corner)


def extract_profile(frac, min_area: float = 2.0, edge_model: str = "radial") -> dict:
    """Profile from voxels only (no ground-truth parameters used).

    frac: (..., NZ, NY, NX, 4); leading batch dims allowed.

    Per slice k:
      a_c    = air fraction of the corner column (mean of the 4 corner voxels) = fraction
               of the slice lying above the stack top (laterally uniform air)
      h      = (air - a_c) / (1 - a_c), clipped to [0, 1]: hole occupancy of the stack part
      Dx     = 4 sqrt(<x^2>), Dy = 4 sqrt(<y^2>): second moments about the cell centre,
               weighted by h (for an ellipse <x^2> = a^2/4, so Dx = 2a).
               Within-voxel model (edge_model="radial", default): a voxel with lateral
               occupancy phi = h / h_ref (h_ref = h of the 4 centre voxels, which removes
               partial *vertical* occupancy, e.g. the recess-bottom slice) is treated as a
               strip of width phi*dx on the side facing the centre along the radial direction
               n: x_eff = x_c - n_x*dx*(1-phi)/2, var_x = n_x^2 (phi dx)^2/12 + (1-n_x^2) dx^2/12.
               phi = 1 gives the exact full-voxel term x_c^2 + dx^2/12. This removes the
               +0.2..1.1 nm bias of the plain uniform-voxel estimator (edge_model="uniform").
      D_eq   = 2 sqrt(A/pi), A = sum(h) * voxel area (slice-averaged hole area; in a slice
               only partly occupied by the hole, e.g. the recess bottom, this is the
               volume-equivalent diameter, smaller than the physical one)
      valid  = a_c < 0.5 and A > min_area [nm^2]; Dx, Dy, D_eq are NaN otherwise.
    Films (corner column): t_mask = DZ*sum f_SiN, t_ox = DZ*sum f_SiO2,
      top_z = Z_TOP - DZ*sum f_air.
    d_rec: centre column (mean of 4 central voxels) air below z = 0, DZ*sum f_air, divided by
      the centre-column air fraction of the slice just above z = 0 (robust to holes narrower
      than the 2x2 centre block; identical otherwise).
    Extra keys: valid (NZ,) bool, hole_area (NZ,) nm^2.
    """
    f = np.asarray(frac, dtype=np.float64)
    if f.shape[-4:] != (NZ, NY, NX, 4):
        raise ValueError(f"frac must end with {(NZ, NY, NX, 4)}, got {f.shape}")
    corner = f[..., _CORNERS[0], _CORNERS[1], :].mean(axis=-2)  # (..., NZ, 4)
    center = f[..., _CENTER[0], _CENTER[1], :].mean(axis=-2)
    a_c = corner[..., AIR]
    air = f[..., AIR]  # (..., NZ, NY, NX)
    denom = np.maximum(1.0 - a_c, 1e-6)[..., None, None]
    h = np.clip((air - a_c[..., None, None]) / denom, 0.0, 1.0)

    s = h.sum(axis=(-1, -2))
    A = s * DXV * DYV
    if edge_model == "uniform":
        ex2 = np.broadcast_to(_XC[None, :]**2 + DXV**2 / 12.0, h.shape)
        ey2 = np.broadcast_to(_YC[:, None]**2 + DYV**2 / 12.0, h.shape)
    elif edge_model == "radial":
        h_ref = h[..., _CENTER[0], _CENTER[1]].mean(-1)[..., None, None]
        phi = np.clip(h / np.maximum(h_ref, 1e-6), 0.0, 1.0)
        shift = -0.5 * (1.0 - phi)
        x_eff = _XG + _NXG * DXV * shift
        y_eff = _YG + _NYG * DYV * shift
        ex2 = x_eff**2 + DXV**2 / 12.0 * (_NXG**2 * phi**2 + 1.0 - _NXG**2)
        ey2 = y_eff**2 + DYV**2 / 12.0 * (_NYG**2 * phi**2 + 1.0 - _NYG**2)
    else:
        raise ValueError("edge_model must be 'radial' or 'uniform'")
    with np.errstate(invalid="ignore", divide="ignore"):
        mx2 = (h * ex2).sum(axis=(-1, -2)) / s
        my2 = (h * ey2).sum(axis=(-1, -2)) / s
        Dx = 4.0 * np.sqrt(mx2)
        Dy = 4.0 * np.sqrt(my2)
    D_eq = 2.0 * np.sqrt(A / np.pi)
    valid = (a_c < 0.5) & (A > min_area)
    nan = np.nan
    Dx = np.where(valid, Dx, nan)
    Dy = np.where(valid, Dy, nan)
    D_eq = np.where(valid, D_eq, nan)

    ze = z_edges()
    below0 = np.clip(np.minimum(ze[:-1], 0.0) - ze[1:], 0.0, DZ) / DZ  # slice part below z=0
    # recess depth: centre-column air below z=0, normalised by the centre-column air of the
    # slice just above z=0 (=1 unless the hole is narrower than the 2x2 centre block)
    k0 = int(np.argmax(below0 > 0)) - 1
    ref = center[..., k0, AIR] if k0 >= 0 else np.ones(center.shape[:-2])
    raw = DZ * (center[..., AIR] * below0).sum(-1)
    d_rec = np.where(ref > 1e-3, raw / np.maximum(ref, 1e-3), 0.0)
    scal = (lambda v: float(v)) if f.ndim == 4 else (lambda v: v)
    return dict(
        z=z_centers(),
        Dx=Dx, Dy=Dy, D_eq=D_eq,
        t_mask=scal(DZ * corner[..., SIN].sum(-1)),
        t_ox=scal(DZ * corner[..., SIO2].sum(-1)),
        d_rec=scal(d_rec),
        top_z=scal(Z_TOP - DZ * a_c.sum(-1)),
        valid=valid,
        hole_area=A,
    )


# --------------------------------------------------------------------------- optical layers
_ORDER = np.array([AIR, SIN, SIO2, SI])  # physical top -> bottom order inside a slice
_CORNER_BLOCK = _CORNERS                  # the 2x2 block around the (periodic) cell corner
_CENTER_BLOCK = _CENTER                   # the 2x2 block around the cell centre
H_EPS = 1e-4                              # regularisation of the h denominator
# Default sub-layer composition rule. "spec" = SPEC v1.3 F2 text (one air-based h per voxel);
# "material" = per-film-material h (exact + volume-conserving, proposed). See reports/voxel_expert.md.
OPTICAL_LAYERS_MODE = "material"  # v1.4 manager decision: per-film hole ratio (0σ vs exact layered reference)


def optical_layers(frac, mode: str | None = None, eps_h: float = H_EPS, merge_tol: float = 1e-9,
                   return_info: bool = False):
    """Split voxel slices into optical sub-layers with the two-phase column model (SPEC v1.3 F2).

    frac: (NZ, NY, NX, 4) volume fractions (single structure, no batch dim).
    Returns frac_layers (L, NY, NX, 4) float64 and thick_nm (L,) float64, top -> bottom,
    sum(thick_nm) == NZ*DZ; consecutive (near-)identical layers are merged (thickness-weighted).

    Per slice k (defined from voxels only):
      * film column c_f = mean of the corner 2x2 block, hole column c_h = mean of the centre
        2x2 block (both renormalised to sum 1). Each column is stacked in the physical order
        air -> Si3N4 -> SiO2 -> Si, its cumulative fractions give material boundaries.
      * sub-layer boundaries = union of both columns' boundaries (<= 7 sub-layers per slice).
      * hole weight per voxel  h = clip((f_air - c_f,air) * d / (d^2 + eps_h^2), 0, 1),
        d = max(c_h,air - c_f,air, 0)  (= (f_air - c_f,air)/d for d >> eps_h; -> 0 smoothly
        when the two columns have the same air content, i.e. no hole in the slice).
      * sub-layer j composition of voxel v: h(v) * [hole-column material of j]
        + (1 - h(v)) * [film-column material of j].
    Exact for unpatterned films, straight (constant-diameter) holes and the recess bottom; the
    only approximation is a slice where the hole diameter changes (mask/oxide step, or the
    oxide taper/bow inside the slice - the latter is the same lateral average as the voxel).
    Thicknesses and compositions are continuous functions of frac (sub-layers appear/vanish
    with zero thickness; the h denominator is regularised instead of switched).

    mode="material" (proposed variant, not SPEC v1.3 default): one hole weight per voxel and
    film material, h_m = (c_f,m - f_m(v)) / T_m, T_m = slice fraction where film material m
    faces a different hole-column material. Conserves every material volume exactly and is
    exact also for a vertical-wall diameter step (mask/oxide) inside a slice.

    return_info=True additionally returns dict(vol_residual=(4,) per-material volume
    [nm^3 per voxel column area] of layers minus voxels, normalised by NZ*DZ).
    """
    mode = OPTICAL_LAYERS_MODE if mode is None else mode
    f = np.asarray(frac, dtype=np.float64)
    if f.shape != (NZ, NY, NX, 4):
        raise ValueError(f"frac must be {(NZ, NY, NX, 4)} (no batch dim), got {f.shape}")
    cf = f[:, _CORNER_BLOCK[0], _CORNER_BLOCK[1], :].mean(axis=1)  # (NZ, 4)
    ch = f[:, _CENTER_BLOCK[0], _CENTER_BLOCK[1], :].mean(axis=1)
    cf = np.clip(cf, 0.0, None); cf /= np.maximum(cf.sum(-1, keepdims=True), 1e-12)
    ch = np.clip(ch, 0.0, None); ch /= np.maximum(ch.sum(-1, keepdims=True), 1e-12)
    Cf = np.cumsum(cf[:, _ORDER], axis=-1)[:, :3]  # (NZ, 3) interior boundaries, from slice top
    Ch = np.cumsum(ch[:, _ORDER], axis=-1)[:, :3]
    pts = np.sort(np.concatenate([np.zeros((NZ, 1)), np.clip(Cf, 0, 1), np.clip(Ch, 0, 1),
                                  np.ones((NZ, 1))], axis=1), axis=1)  # (NZ, 8)
    t = np.diff(pts, axis=1) * DZ  # (NZ, 7) sub-layer thicknesses
    mid = 0.5 * (pts[:, 1:] + pts[:, :-1])  # (NZ, 7)
    mf = _ORDER[np.minimum((mid[..., None] > Cf[:, None, :]).sum(-1), 3)]  # film material (NZ,7)
    mh = _ORDER[np.minimum((mid[..., None] > Ch[:, None, :]).sum(-1), 3)]  # hole material

    t = t.reshape(-1)
    keep = np.nonzero(t > 0.0)[0]  # zero-thickness sub-layers are optically void
    t = t[keep]
    ks = keep // 7  # slice index of every kept sub-layer
    mf, mh = mf.reshape(-1)[keep], mh.reshape(-1)[keep]
    if mode == "spec":
        d = np.maximum(ch[:, AIR] - cf[:, AIR], 0.0)
        g = d / (d * d + eps_h * eps_h)
        h = np.clip((f[..., AIR] - cf[:, AIR, None, None]) * g[:, None, None], 0.0, 1.0)  # (NZ,NY,NX)
        hj = h[ks]
    elif mode == "material":
        # T[k, m]: slice fraction where film material m faces a different hole material
        T = np.zeros((NZ, 4))
        np.add.at(T, (ks, mf), np.where(mf != mh, t / DZ, 0.0))
        g = T / (T * T + eps_h * eps_h)
        hm = np.clip((cf[:, None, None, :] - f) * g[:, None, None, :], 0.0, 1.0)  # (NZ,NY,NX,4)
        hj = hm[ks, :, :, mf]
    else:
        raise ValueError("mode must be 'spec' or 'material'")
    eye = np.eye(4)
    lay = hj[..., None] * eye[mh][:, None, None, :] + (1.0 - hj[..., None]) * eye[mf][:, None, None, :]

    # merge consecutive identical layers (thickness-weighted mean of near-identical ones)
    diff = np.abs(np.diff(lay.reshape(len(t), -1), axis=0)).max(axis=1)
    new = np.concatenate([[True], diff > merge_tol])
    starts = np.nonzero(new)[0]
    ng = len(starts)
    tm = np.add.reduceat(t, starts)
    lm = np.add.reduceat(lay * t[:, None, None, None], starts, axis=0) / tm[:, None, None, None]
    tm *= (NZ * DZ) / tm.sum()  # remove round-off so the total is exactly NZ*DZ
    if not return_info:
        return lm, tm
    vol_l = (lm * tm[:, None, None, None]).sum(0)
    vol_v = f.sum(0) * DZ
    res = (vol_l - vol_v).mean(axis=(0, 1)) / (NZ * DZ)
    res_max = np.abs(vol_l - vol_v).max(axis=(0, 1)) / DZ
    return lm, tm, dict(vol_residual=res, vol_residual_voxel_max=res_max, n_layers=ng)


# --------------------------------------------------------------------------- comparison
def iou(frac_a, frac_b) -> dict:
    """Soft IoU per material: sum(min)/sum(max) over all voxels (and batch dims), + 'mean'.

    A material absent from both inputs scores 1.0.
    """
    a = np.asarray(frac_a, dtype=np.float64)
    b = np.asarray(frac_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    axes = tuple(range(a.ndim - 1))
    mn = np.minimum(a, b).sum(axis=axes)
    mx = np.maximum(a, b).sum(axis=axes)
    out = {}
    for m, name in enumerate(MATERIALS):
        out[name] = float(mn[m] / mx[m]) if mx[m] > 0 else 1.0
    out["mean"] = float(np.mean([out[n] for n in MATERIALS]))
    return out


def cross_section(frac, axis: str = "x", index=None) -> dict:
    """Vertical cross-section for display.

    axis="x": x-z plane (horizontal coordinate x, N = NX) through row(s) iy;
    axis="y": y-z plane (horizontal coordinate y, N = NY) through column(s) ix.
    index=None: the hole centre PX/2 lies on the boundary between rows NY/2-1 and NY/2
    (columns NX/2-1, NX/2), so those two rows (columns) are averaged -> symmetric section
    through the hole centre. Integer index: that single row (column).
    Returns dict(labels=(NZ,N) int8 argmax material, frac=(NZ,N,4) float32,
                 z=(NZ,) centres, coord=(N,) voxel centres in nm, axis, index).
    """
    f = np.asarray(frac, dtype=np.float32)
    if axis == "x":
        rows = [NY // 2 - 1, NY // 2] if index is None else [int(index)]
        sec = f[:, rows, :, :].mean(axis=1)
        coord = x_centers()
    elif axis == "y":
        cols = [NX // 2 - 1, NX // 2] if index is None else [int(index)]
        sec = f[:, :, cols, :].mean(axis=2)
        coord = y_centers()
    else:
        raise ValueError("axis must be 'x' or 'y'")
    return dict(labels=np.argmax(sec, axis=-1).astype(np.int8), frac=sec.astype(np.float32),
                z=z_centers(), coord=coord, axis=axis, index=index)


def profile_to_vector(prof: dict) -> np.ndarray:
    """Optional helper: flatten a profile dict to [Dx(NZ), Dy(NZ), t_mask, t_ox, d_rec, top_z]
    (NaN kept). Works for single profiles only."""
    return np.concatenate([np.asarray(prof["Dx"]).ravel(), np.asarray(prof["Dy"]).ravel(),
                           [prof["t_mask"], prof["t_ox"], prof["d_rec"], prof["top_z"]]])
