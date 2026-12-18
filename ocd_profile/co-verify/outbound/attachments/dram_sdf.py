"""SDF-Voxel for the DRAM BCAT WL trench (SPEC D4, owner: ocd-voxel-expert).

The geometry comes only from `ocdvox.dram_geometry` (derived, straight_cd, aa_width, validate_params).
This module does not copy any of its constants.
Coordinates are in nm and follow dram_geometry: x in [0, PX] (WL pitch, trench centre x = PX/2), y in [0, PY]
(along the WL, AA centre y = PY/2, STI centre y = 0 = PY), and z with the Si top at z = 0 (negative below).
Quadrant coordinates: X = |x - PX/2|, Y = |y - PY/2|.  Materials: 0 air, 1 Si, 2 SiO2, 3 Si3N4.

PUBLIC API (other agents import this; the signatures are fixed)
---------------------------------------------------------------
sdf(params, x, y, z, material="Si", return_grad=False) -> phi  (broadcast shape of x, y, z)
    Signed distance [nm]: phi < 0 inside, phi = 0 on the boundary.  material can be "air" | "Si" | "SiO2" |
    "Si3N4" | "solid" (= not air) or an index 0..3.  return_grad=True -> (phi, n), where n (..., 3) is the
    unit gradient in absolute (x, y, z).
sdf_all(params, x, y, z) -> (phi (4, ...), mat (...) int8)          SDF of all 4 materials + material index
sdf_to_frac(params, ns=(4, 4, 16), mode="ramp") -> frac (NZ, NY, NX, 4) float32
    SDF-Voxel rasterization (same grid and convention as dram_voxel.voxelize).  mode "ramp" = area weighting
    (linear ramp clip(1/2 - phi/w), w = |n_x|dx + |n_y|dy + |n_z|dz, over ns sub-cells per voxel).
    mode "threshold" = phi < 0 -> 1 on the same sub-samples (control).  mode "center" = phi < 0 at the voxel
    centre only (control: 1 sample per voxel).
hfin_from_sdf(params, method="root") -> dict
    Level-set (phi = 0) extraction.  method "root" = bisection to 1e-10 nm on the continuous SDF.
    method "grid" = phi sampled only at the 5 nm voxel z-centres, then the zero crossing is linearly
    interpolated (shows how accurate a stored SDF-voxel field is).
    Keys: d_act, d_sti, h_fin (= d_sti - d_act), z0 (Si top), z_act, z_sti (bottom z),
          z_cd (M,), cd_aa (M,), cd_sti (M,) (CD(z) of the AA-row / STI-row trench, root method, 0.25 nm step).
hfin_from_frac(frac, extrap=True) -> dict          voxel path (truth, ML prediction or regression-result voxels)
    Keys: d_act, d_sti, h_fin   (level set at the trench axis: volume-matched interface height in a 5-slice
                                 window around the f = 1/2 crossing (sub-voxel, robust to voxel noise elsewhere in
                                 the column) + parabolic extrapolation in x to X = 0 using the next column;
                                 extrap=False -> no x extrapolation)
          d_act_win, d_sti_win, h_fin_win, z0_win   (window definition = dram_metrics(extract_profile), whole column)
          z0, z_act, z_sti, z_cd (NZ,) slice centres, cd_aa (NZ,), cd_sti (NZ,) (slice-mean trench CD, NaN outside),
    Depths are positive [nm] below the Si top z0; z_* are dram_geometry z coordinates.  Input frac is cleaned
    (clip >= 0, x/y mirror average, sum = 1), so ML-predicted voxels can be passed directly.
          curv_act, curv_sti (fitted bottom curvature c of depth(X) = D - c X^2 [1/nm])
cross_sections(params, res=0.5, contour_res=0.25, z_range=(-200, 50)) -> dict
    "xz": AA-row centre (y = PY/2) x-z section,  "yz": WL-trench centre (x = PX/2) y-z section.
    Each section is a dict: {"h": horizontal coordinates (n_h,) [x or y, nm], "z": (n_z,) top -> bottom,
                    "mat": (n_z, n_h) int8 material map,
                    "contours": {material name: [ (n, 2) polyline array of (h, z) ], ...}  (phi_m = 0),
                    "axis": "x" | "y", "at": the fixed coordinate}
    + "markers": {z0, z_act, z_sti, d_act, d_sti, h_fin}
cross_sections_frac(frac) -> dict          voxel-resolution sections (argmax map + 0.5 fraction contours) of any voxel

SDF construction (documented choice: analytic piece-wise distance, no numerical EDT)
------------------------------------------------------------------------------------
Each material is a union of pieces.  air = {z >= z_top} + hard-mask opening box + pad opening box + T_aa + T_sti.
Si3N4 = hard-mask box.  SiO2 = pad box + STI wall.  Si = AA wall.  Trench T_r = {Y in row r} x R_r, where R_r is
the 2-D (X, z) trench region of row r.  Wall = {Y in row r} x ({z <= 0} minus R_r).
Its boundary curve C_r (rounded bottom + side wall) is the exact dram_geometry curve
(x_r(z) = a_r(z) R(z + D_r; h_r)), sampled as a fixed-count polyline: theta-uniform in the rounding zone
(s = h(1 - cos theta), x = a(z) sin theta, N_ROUND points) and z-uniform on the straight wall (N_STRAIGHT points).
The distance to the polyline is exact (KD-tree k-nearest vertices + adjacent segments).  Inside tests use the
same polyline, so the zero set is the polyline.  Its deviation from the true curve is <= sagitta: 1e-5 nm on the
wall and 6e-3 nm in the sharpest rounding (rnd = 0.05).
  * outside distance to a piece: exact for boxes; for T_r and the walls the product rule sqrt(dY^2 + d_2D^2)
    is exact except that the AA width taper W(z) is evaluated at the query z (aa_tap <= 4 nm / 100 nm ->
    relative error <= 2e-4).
  * phi_m = dist(p, M) outside; inside phi_m = -min_{m' != m} dist(p, M') (exact: the complement of M is the
    union of the other materials).  So internal faces between pieces of the same material never produce a fake
    zero.
  * Unit cell mirror planes (X = 0, X = PX/2, Y = 0, Y = PY/2) are not boundaries: from inside the quadrant the
    nearest mirror image is never closer.  The grid bottom Z_BOT is not a boundary either (STI / Si extend below,
    as in dram_voxel.voxelize; the RCWA substrate starts there).
  * phi is continuous in (x, y, z) and in the parameters.  The polyline vertices move continuously and the
    vertex count is fixed, so there is no threshold branch.  |grad phi| = 1 almost everywhere.
Accuracy against a numerical EDT reference (0.1 nm mask): see reports/dram_sdf_voxel.md and
results/dram/hfin/sdf_checks.json.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from ocdvox import dram_geometry as D

AIR, SI, SIO2, SIN = D.AIR, D.SI, D.SIO2, D.SIN
MATERIALS = D.MATERIALS
N_MAT = D.N_MAT
PX, PY, NX, NY, NZ, DZ = D.PX, D.PY, D.NX, D.NY, D.NZ, D.DZ
Z_TOP, Z_BOT = D.Z_TOP, D.Z_BOT
DXV, DYV = D.DXV, D.DYV
_QX, _QY = NX // 2, NY // 2

N_STRAIGHT = 1500     # straight side-wall polyline points (z-uniform, <= 0.09 nm spacing)
N_ROUND = 400         # rounded-bottom polyline points (theta-uniform)
KNN = 6               # k-nearest vertices for the polyline distance
NS_DEFAULT = (4, 4, 16)  # sub-cells per voxel (x, y, z): 0.3125 x 0.25 x 0.3125 nm (nz 8 -> 16: edge ripple 5x smaller)

_MAT_IDX = {"air": AIR, "Si": SI, "SiO2": SIO2, "Si3N4": SIN, "SiN": SIN}


# --------------------------------------------------------------------------- geometry cache
class _Geo:
    """Pre-computed geometry for one parameter vector (polylines and KD trees of the two trench rows)."""

    def __init__(self, params):
        p = D.validate_params(params)
        d = D.derived(p)
        self.p, self.d = p, d
        self.zt, self.zp = float(d["z_top"]), float(d["z_pad"])
        self.ch, self.cp = 0.5 * float(d["cd_hm"]), 0.5 * float(d["cd_pad"])
        self.rows = {}
        for r, Dr, h, dl in (("aa", d["d_si"], d["h_rnd_si"], 0.0), ("sti", d["d_sti"], d["h_rnd_sti"], p[10])):
            Dr, h = float(Dr), float(h)
            a = lambda z, dl=dl: 0.5 * (D.straight_cd(p, z) + dl)  # noqa: E731
            th = np.linspace(0.0, 0.5 * np.pi, N_ROUND)
            zr = -Dr + h * (1.0 - np.cos(th))
            xr = a(zr) * np.sin(th)
            zs = np.linspace(-Dr + h, 0.0, N_STRAIGHT)[1:]
            V = np.concatenate([np.stack([xr, zr], 1), np.stack([a(zs), zs], 1)])
            self.rows[r] = dict(D=Dr, h=h, a0=float(V[-1, 0]), V=V, tree=cKDTree(V),
                                zc=V[:, 1].copy(), xc=V[:, 0].copy())

    def w(self, z):
        return 0.5 * D.aa_width(self.p, z)


@lru_cache(maxsize=16)
def _geo_cached(key: bytes) -> _Geo:
    return _Geo(np.frombuffer(key, dtype=np.float64))


def _geo(params) -> _Geo:
    p = np.ascontiguousarray(np.asarray(params, dtype=np.float64))
    return _geo_cached(p.tobytes())


# --------------------------------------------------------------------------- distance primitives
def _polyline_vec(row, P):
    """Displacement P - q to the nearest point q on the polyline (N, 2) -> (N, 2)."""
    V, tree = row["V"], row["tree"]
    n = V.shape[0]
    _, idx = tree.query(P, k=KNN)
    S = np.concatenate([np.clip(idx - 1, 0, n - 2), np.clip(idx, 0, n - 2)], axis=1)   # segment starts (N, 2K)
    A = V[S]
    AB = V[S + 1] - A
    AP = P[:, None, :] - A
    L2 = np.maximum((AB * AB).sum(-1), 1e-30)
    t = np.clip((AP * AB).sum(-1) / L2, 0.0, 1.0)
    dv = AP - t[..., None] * AB
    j = np.argmin((dv * dv).sum(-1), axis=1)
    return dv[np.arange(P.shape[0]), j]


def _row_2d(row, X, Z):
    """Outside-distance vectors (X, z) to the trench region R and to the wall {z<=0} minus R, for one row."""
    xb = np.interp(Z, row["zc"], row["xc"])
    inR = (Z > -row["D"]) & (Z <= 0.0) & (X < xb)
    inW = (Z <= 0.0) & ~inR
    dv = _polyline_vec(row, np.stack([X, Z], 1))
    dC = (dv * dv).sum(1)
    a0 = row["a0"]
    # trench top segment {z = 0, X <= a0} and wall top {z = 0, X >= a0}
    tR = np.stack([X - np.minimum(X, a0), Z], 1)
    tW = np.stack([X - np.maximum(X, a0), Z], 1)
    vR = np.where(((tR * tR).sum(1) < dC)[:, None], tR, dv)
    vW = np.where(((tW * tW).sum(1) < dC)[:, None], tW, dv)
    vR[inR] = 0.0
    vW[inW] = 0.0
    return vR, vW


def _dist_all(G: _Geo, X, Y, Z):
    """Outside distance vectors to all 4 materials. Inputs are flat quadrant coordinates (N,).
    -> V (4, N, 3) displacement p - q (q = nearest point of material m; 0 inside)."""
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64); Z = np.asarray(Z, np.float64)
    N = X.size
    zt, zp, ch, cp = G.zt, G.zp, G.ch, G.cp
    w = G.w(Z)
    vy_aa = np.maximum(Y - w, 0.0)           # to {Y <= w}
    vy_st = np.minimum(Y - w, 0.0)           # to {Y >= w}
    R_aa, W_aa = _row_2d(G.rows["aa"], X, Z)
    R_st, W_st = _row_2d(G.rows["sti"], X, Z)
    zero = np.zeros(N)
    z_hm = Z - np.clip(Z, zp, zt)
    z_pd = Z - np.clip(Z, 0.0, zp)

    def piece(vx, vy, vz):
        return np.stack([vx, vy, vz], 1)

    def vmin(*vs):
        out = vs[0]
        dd = (out * out).sum(1)
        for v in vs[1:]:
            d2 = (v * v).sum(1)
            b = d2 < dd
            out = np.where(b[:, None], v, out)
            dd = np.where(b, d2, dd)
        return out

    air = vmin(piece(zero, zero, np.minimum(Z - zt, 0.0)),
               piece(np.maximum(X - ch, 0.0), zero, z_hm),
               piece(np.maximum(X - cp, 0.0), zero, z_pd),
               piece(R_aa[:, 0], vy_aa, R_aa[:, 1]),
               piece(R_st[:, 0], vy_st, R_st[:, 1]))
    si = piece(W_aa[:, 0], vy_aa, W_aa[:, 1])
    ox = vmin(piece(np.minimum(X - cp, 0.0), zero, z_pd),
              piece(W_st[:, 0], vy_st, W_st[:, 1]))
    sn = piece(np.minimum(X - ch, 0.0), zero, z_hm)
    return np.stack([air, si, ox, sn])


def _phi_from_vec(V):
    """(4, N, 3) outside vectors -> phi (4, N), grad (4, N, 3) (quadrant coords), material (N,)."""
    d = np.sqrt((V * V).sum(-1))                       # (4, N)
    mat = np.argmin(d, axis=0)
    phi = np.empty_like(d)
    grad = np.zeros_like(V)
    for m in range(N_MAT):
        others = [k for k in range(N_MAT) if k != m]
        do = d[others]
        jo = np.argmin(do, axis=0)
        dmin = do[jo, np.arange(d.shape[1])]
        vo = V[others][jo, np.arange(d.shape[1])]
        inside = d[m] <= 0.0
        phi[m] = np.where(inside, -dmin, d[m])
        g_out = V[m] / np.maximum(d[m], 1e-300)[:, None]
        g_in = -vo / np.maximum(dmin, 1e-300)[:, None]
        grad[m] = np.where(inside[:, None], g_in, g_out)
    return phi, grad, mat.astype(np.int8)


def _quad(x, y, z):
    x, y, z = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(z, np.float64))
    shape = x.shape
    return np.abs(x.ravel() - 0.5 * PX), np.abs(y.ravel() - 0.5 * PY), z.ravel().copy(), shape, \
        np.sign(x.ravel() - 0.5 * PX), np.sign(y.ravel() - 0.5 * PY)


def sdf_all(params, x, y, z):
    """phi (4, *shape) for air, Si, SiO2, Si3N4, and material index (*shape) int8. Coordinates are absolute (nm)."""
    G = _geo(params)
    X, Y, Z, shape, _, _ = _quad(x, y, z)
    phi, _, mat = _phi_from_vec(_dist_all(G, X, Y, Z))
    return phi.reshape((N_MAT,) + shape), mat.reshape(shape)


def material_map(params, x, y, z) -> np.ndarray:
    """Material index (int8) from the SDF pieces (same definition as dram_geometry.material_at up to the polyline)."""
    return sdf_all(params, x, y, z)[1]


def sdf(params, x, y, z, material="Si", return_grad: bool = False):
    """Signed distance [nm] to the boundary of `material` (phi < 0 inside). See the module docstring."""
    G = _geo(params)
    X, Y, Z, shape, sx, sy = _quad(x, y, z)
    phi, grad, _ = _phi_from_vec(_dist_all(G, X, Y, Z))
    if isinstance(material, str) and material == "solid":
        ph, g = -phi[AIR], -grad[AIR]
    else:
        m = _MAT_IDX[material] if isinstance(material, str) else int(material)
        ph, g = phi[m], grad[m]
    if not return_grad:
        return ph.reshape(shape)
    g = g.copy()
    g[:, 0] *= np.where(sx == 0, 1.0, sx)
    g[:, 1] *= np.where(sy == 0, 1.0, sy)
    return ph.reshape(shape), g.reshape(shape + (3,))


# --------------------------------------------------------------------------- SDF -> voxel fractions
def _mirror_quadrant(q):
    qx = np.concatenate([q[..., :, ::-1, :], q], axis=-2)
    return np.concatenate([qx[..., ::-1, :, :], qx], axis=-3)


def sdf_to_frac(params, ns=NS_DEFAULT, mode: str = "ramp") -> np.ndarray:
    """SDF-Voxel rasterization -> frac (NZ, NY, NX, 4) float32 (k = 0 top, [iy, ix], sum = 1).

    ramp      : occupancy of a sub-cell = clip(1/2 - phi_m / w_m, 0, 1), w_m = |n_x| dx + |n_y| dy + |n_z| dz
                (exact for a plane parallel to a sub-cell face and exact on average for a tilted plane),
                normalised over the 4 materials and averaged over ns = (nx, ny, nz) sub-cells.
                Voxels whose centre is farther than (half diagonal + ramp) from every boundary are filled
                directly (|grad phi| <= 1).
    threshold : same sub-samples, occupancy = 1 for the material containing the sample (phi < 0).
    center    : 1 sample per voxel (voxel centre, phi < 0) = the ML-03 control.
    """
    G = _geo(params)
    nx, ny, nz = (1, 1, 1) if mode == "center" else tuple(int(v) for v in ns)
    dx, dy, dz = DXV / nx, DYV / ny, DZ / nz
    xc = (np.arange(_QX) + 0.5) * DXV
    yc = (np.arange(_QY) + 0.5) * DYV
    zc = Z_TOP - (np.arange(NZ) + 0.5) * DZ
    Zc, Yc, Xc = np.meshgrid(zc, yc, xc, indexing="ij")          # (NZ, QY, QX)
    phi_c, _, mat_c = _phi_from_vec(_dist_all(G, Xc.ravel(), Yc.ravel(), Zc.ravel()))
    q = np.zeros((NZ * _QY * _QX, N_MAT))
    if mode == "center":
        q[np.arange(q.shape[0]), mat_c] = 1.0
        return _mirror_quadrant(q.reshape(NZ, _QY, _QX, N_MAT)).astype(np.float32)
    r_pure = 0.5 * np.sqrt(DXV ** 2 + DYV ** 2 + DZ ** 2) + 0.5 * (dx + dy + dz) + 0.05
    depth = -phi_c[mat_c, np.arange(mat_c.size)]
    pure = depth > r_pure
    q[np.flatnonzero(pure), mat_c[pure]] = 1.0
    idx = np.flatnonzero(~pure)
    if idx.size:
        ox = (np.arange(nx) + 0.5) * dx - 0.5 * DXV
        oy = (np.arange(ny) + 0.5) * dy - 0.5 * DYV
        oz = (np.arange(nz) + 0.5) * dz - 0.5 * DZ
        OZ, OY, OX = np.meshgrid(oz, oy, ox, indexing="ij")
        OX, OY, OZ = OX.ravel(), OY.ravel(), OZ.ravel()
        S = OX.size
        chunk = max(1, 400_000 // S)
        for c0 in range(0, idx.size, chunk):
            ii = idx[c0:c0 + chunk]
            X = (Xc.ravel()[ii][:, None] + OX[None, :]).ravel()
            Y = (Yc.ravel()[ii][:, None] + OY[None, :]).ravel()
            Z = (Zc.ravel()[ii][:, None] - OZ[None, :]).ravel()
            phi, grad, mat = _phi_from_vec(_dist_all(G, X, Y, Z))
            if mode == "threshold":
                occ = np.zeros((N_MAT, X.size))
                occ[mat, np.arange(X.size)] = 1.0
            elif mode == "ramp":
                wr = np.abs(grad[..., 0]) * dx + np.abs(grad[..., 1]) * dy + np.abs(grad[..., 2]) * dz
                wr = np.maximum(wr, 1e-9)
                occ = np.clip(0.5 - phi / wr, 0.0, 1.0)
                occ /= occ.sum(0, keepdims=True)
            else:
                raise ValueError(mode)
            q[ii] = occ.reshape(N_MAT, ii.size, S).mean(-1).T
    q = q.reshape(NZ, _QY, _QX, N_MAT)
    q /= q.sum(-1, keepdims=True)
    return _mirror_quadrant(q).astype(np.float32)


# --------------------------------------------------------------------------- level-set extraction (SDF)
def _bisect(f, lo, hi, n_iter=48):
    """First sign change of f along [lo, hi] (arrays). f(lo) > 0 >= f(hi) is assumed (single crossing)."""
    lo = np.array(lo, np.float64); hi = np.array(hi, np.float64)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        pos = f(mid) > 0.0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return 0.5 * (lo + hi)


def _phi_q(G, m, X, Y, Z):
    X, Y, Z = np.broadcast_arrays(np.asarray(X, np.float64), np.asarray(Y, np.float64), np.asarray(Z, np.float64))
    phi, _, _ = _phi_from_vec(_dist_all(G, X.ravel(), Y.ravel(), Z.ravel()))
    return phi[m].reshape(X.shape)


def _grid_crossing(zs, ph):
    """Linear interpolation of the first + -> - crossing of ph sampled at zs (descending)."""
    s = np.flatnonzero((ph[:-1] > 0) & (ph[1:] <= 0))
    if s.size == 0:
        return np.nan
    k = s[0]
    return zs[k] + (zs[k + 1] - zs[k]) * ph[k] / (ph[k] - ph[k + 1])


CD_DZ = 0.25   # CD(z) step of the SDF extraction [nm]


def hfin_from_sdf(params, method: str = "root") -> dict:
    """H_fin and CD(z) from the level set phi = 0 (see the module docstring)."""
    G = _geo(params)
    hy = 0.5 * PY
    if method == "root":
        z_act = float(_bisect(lambda z: _phi_q(G, SI, 0.0, 0.0, z), 0.0, Z_BOT))
        z_sti = float(_bisect(lambda z: _phi_q(G, SIO2, 0.0, hy, z), 0.0, Z_BOT))
        # Si top at the x edge column (between trenches), AA centre: SiO2/Si (pad) interface
        z0 = float(_bisect(lambda z: _phi_q(G, SI, 0.5 * PX, 0.0, z), Z_TOP, Z_BOT))
    elif method == "grid":
        zs = Z_TOP - (np.arange(NZ) + 0.5) * DZ
        sub = zs < 0.0
        z_act = _grid_crossing(zs[sub], _phi_q(G, SI, 0.0, 0.0, zs[sub]))
        z_sti = _grid_crossing(zs[sub], _phi_q(G, SIO2, 0.0, hy, zs[sub]))
        z0 = _grid_crossing(zs, _phi_q(G, SI, 0.5 * PX, 0.0, zs))
    else:
        raise ValueError(method)
    out = dict(z0=z0, z_act=z_act, z_sti=z_sti, d_act=z0 - z_act, d_sti=z0 - z_sti)
    out["h_fin"] = out["d_sti"] - out["d_act"]
    # CD(z): first air -> wall crossing along X in each row (bisection on phi_air)
    zz = -CD_DZ * np.arange(1, int(np.floor(G.rows["sti"]["D"] / CD_DZ)) + 1)
    for key, Yv, row in (("cd_aa", 0.0, "aa"), ("cd_sti", hy, "sti")):
        inside = zz > -G.rows[row]["D"]
        xs = _bisect(lambda X: -_phi_q(G, AIR, X, Yv, zz), np.zeros_like(zz), np.full_like(zz, 0.5 * PX))
        out[key] = np.where(inside, 2.0 * xs, np.nan)
    out["z_cd"] = zz
    return out


# --------------------------------------------------------------------------- level-set extraction (voxel)
_RC = np.array([NY // 2 - 1, NY // 2])     # AA centre rows
_RE = np.array([0, NY - 1])                # STI centre rows
_C1 = np.array([NX // 2 - 1, NX // 2])     # trench axis columns   X in [0, DXV]
_C2 = np.array([NX // 2 - 2, NX // 2 + 1])  # next columns          X in [DXV, 2 DXV]
_CE = np.array([0, NX - 1])                # x edge columns (between trenches)


def _clean(frac):
    f = np.clip(np.nan_to_num(np.asarray(frac, dtype=np.float64)), 0.0, None)
    if f.shape != (NZ, NY, NX, N_MAT):
        raise ValueError(f"frac must be ({NZ}, {NY}, {NX}, {N_MAT}), got {f.shape}")
    f = 0.5 * (f + f[:, ::-1]); f = 0.5 * (f + f[:, :, ::-1])
    s = f.sum(-1, keepdims=True)
    return np.where(s > 1e-12, f / np.maximum(s, 1e-12), np.eye(N_MAT)[AIR])


def _col_bottom(f, rows, cols, m, z0):
    """Window-definition interface height (dram_metrics): the volume of material m below z0 in the column window
    equals z_bottom - Z_BOT  ->  z_bottom = Z_BOT + sum(f_m dz) (whole column; exact for a horizontal interface)."""
    e = Z_TOP - DZ * np.arange(NZ + 1)
    below = np.clip(np.minimum(e[:-1], z0) - e[1:], 0.0, None)          # length of each slice below z0
    fm = f[:, rows][:, :, cols, m].mean(axis=(1, 2))
    return Z_BOT + np.minimum(fm * DZ, below).sum()


LOCAL_HALF = 2   # level-set window: slices k*-2 .. k*+2 around the first f >= 1/2 slice (25 nm)


def _col_local(g, z_start=Z_TOP, half=LOCAL_HALF):
    """Level-set interface height in one column profile g (NZ,) = fraction of the lower material (0 above, 1 below).
    k* = first slice (top -> down, slice top <= z_start) with g >= 1/2; within the window W = k*-half .. k*+half
    the interface is where the volume matches: z_i = bottom(W) + sum_W g dz (exact for a horizontal interface,
    and only the 5 slices around the interface contribute -> noise in the rest of the column is ignored)."""
    e = Z_TOP - DZ * np.arange(NZ + 1)
    cand = np.flatnonzero((e[:-1] <= z_start + 1e-9) & (g >= 0.5))
    if cand.size == 0:
        return np.nan
    first = int(np.flatnonzero(e[:-1] <= z_start + 1e-9)[0])
    k = int(cand[0])
    k0, k1 = max(k - half, first), min(k + half, NZ - 1)
    zi = e[k1 + 1] + float(np.clip(g[k0:k1 + 1], 0.0, 1.0).sum()) * DZ
    return float(np.clip(zi, e[k1 + 1], e[k0]))


def hfin_from_frac(frac, extrap: bool = True, c_cap: float = 0.5) -> dict:
    """H_fin, D_act, D_sti and CD(z) from a voxel field (truth, ML prediction or regression result).

    level set (keys d_act, d_sti, h_fin, z0, z_act, z_sti):
      z_i of each column from _col_local (5-slice volume window around the f = 1/2 crossing: sub-voxel and robust
      to voxel noise far from the interface).  Trench axis columns X in [0, DXV] give d1.  With extrap, the next
      columns X in [DXV, 2 DXV] give the bottom curvature, depth(X) = D - c X^2  ->  D = d1 + c DXV^2 / 3
      (column means of X^2: DXV^2/3, 7 DXV^2/3, c = (d1 - d2) / (2 DXV^2)).  c is limited smoothly to
      [0, c_cap] and fades to 0 for c > 2 c_cap (column 2 touches the side wall, narrow STI bottom).
      z0 (Si top) = level set of f_Si in the x-edge columns of the AA rows.
    window (keys *_win): the dram_geometry.dram_metrics definition (whole-column integrals, z0 likewise).
    CD(z): slice-mean trench CD = air width of the AA / STI centre rows divided by the trench share of the slice
      (slices below the Si top only; NaN outside the trench)."""
    f = _clean(frac)
    e = Z_TOP - DZ * np.arange(NZ + 1)
    zc = 0.5 * (e[:-1] + e[1:])
    g_e = f[:, _RC][:, :, _CE, SI].mean(axis=(1, 2))
    z0_win = Z_BOT + float(g_e.sum() * DZ)
    z0 = _col_local(g_e)
    out = dict(z0=z0, z0_win=z0_win)
    for key, rows, m in (("act", _RC, SI), ("sti", _RE, SIO2)):
        g1 = f[:, rows][:, :, _C1, m].mean(axis=(1, 2))
        g2 = f[:, rows][:, :, _C2, m].mean(axis=(1, 2))
        d1 = z0 - _col_local(g1, z0)
        d2 = z0 - _col_local(g2, z0)
        c = (d1 - d2) / (2.0 * DXV ** 2) if np.isfinite(d2) else 0.0
        cs = c_cap * np.tanh(max(c, 0.0) / c_cap) * np.exp(-(max(c - c_cap, 0.0) / c_cap) ** 2)
        out[f"d_{key}"] = float(d1 + cs * DXV ** 2 / 3.0) if extrap else float(d1)
        out[f"d_{key}_win"] = float(z0_win - _col_bottom(f, rows, _C1, m, z0_win))
        out[f"curv_{key}"] = float(c)
    out["h_fin"] = out["d_sti"] - out["d_act"]
    out["h_fin_win"] = out["d_sti_win"] - out["d_act_win"]
    out["z_act"] = z0 - out["d_act"]
    out["z_sti"] = z0 - out["d_sti"]
    for key, rows, D_ in (("cd_aa", _RC, out["d_act"]), ("cd_sti", _RE, out["d_sti"])):
        air = f[:, rows][..., AIR].mean(1).sum(-1) * DXV                    # air width per slice
        frac_tr = np.clip((np.minimum(e[:-1], z0) - np.maximum(e[1:], z0 - D_)) / DZ, 0.0, 1.0)
        ok = (e[:-1] <= z0 + 0.5) & (frac_tr > 0.2)                       # slice below the Si top, in the trench
        out[key] = np.where(ok, air / np.maximum(frac_tr, 1e-9), np.nan)
    out["z_cd"] = zc
    return out


# --------------------------------------------------------------------------- cross sections
def _contours(h, z, phi):
    import contourpy
    gen = contourpy.contour_generator(h, z, phi, line_type="Separate")
    return [np.asarray(c, np.float64) for c in gen.lines(0.0) if len(c) >= 2]


def cross_sections(params, res: float = 0.5, contour_res: float = 0.25, z_range=(Z_BOT, Z_TOP)) -> dict:
    """Dashboard cross sections (see the module docstring). Materials are on cell-centred grids of step res.
    Contours phi_m = 0 come from contourpy on a contour_res grid of the SDF."""
    G = _geo(params)
    zlo, zhi = float(z_range[0]), float(z_range[1])
    out = {}
    for name, axis, L, at in (("xz", "x", PX, 0.5 * PY), ("yz", "y", PY, 0.5 * PX)):
        sec = dict(axis=axis, at=at)
        nh = int(round(L / res)); nzz = int(round((zhi - zlo) / res))
        hh = (np.arange(nh) + 0.5) * L / nh
        zz = zhi - (np.arange(nzz) + 0.5) * (zhi - zlo) / nzz
        Hm, Zm = np.meshgrid(hh, zz)
        xy = (Hm, np.full_like(Hm, at)) if axis == "x" else (np.full_like(Hm, at), Hm)
        sec["h"], sec["z"] = hh, zz
        sec["mat"] = material_map(G.p, xy[0], xy[1], Zm)
        nh2 = int(round(L / contour_res)) + 1; nz2 = int(round((zhi - zlo) / contour_res)) + 1
        h2 = np.linspace(0.0, L, nh2); z2 = np.linspace(zhi, zlo, nz2)
        H2, Z2 = np.meshgrid(h2, z2)
        xy2 = (H2, np.full_like(H2, at)) if axis == "x" else (np.full_like(H2, at), H2)
        phi, _ = sdf_all(G.p, xy2[0], xy2[1], Z2)
        sec["contours"] = {MATERIALS[m]: _contours(h2, z2, phi[m]) for m in range(N_MAT)}
        out[name] = sec
    hf = hfin_from_sdf(G.p)
    out["markers"] = {k: float(hf[k]) for k in ("z0", "z_act", "z_sti", "d_act", "d_sti", "h_fin")}
    return out


def cross_sections_frac(frac) -> dict:
    """Voxel-resolution sections of any voxel field: xz = AA centre rows mean, yz = trench axis columns mean.
    mat = argmax material, contours = 0.5 level of each material fraction (VOF interface), coordinates in nm."""
    f = _clean(frac)
    zc = Z_TOP - (np.arange(NZ) + 0.5) * DZ
    out = {}
    for name, sl, n, step in (("xz", f[:, _RC].mean(1), NX, DXV), ("yz", f[:, :, _C1].mean(2), NY, DYV)):
        hh = (np.arange(n) + 0.5) * step
        out[name] = dict(axis=name[0], h=hh, z=zc, frac=sl, mat=np.argmax(sl, -1).astype(np.int8),
                         contours={MATERIALS[m]: _contours(hh, zc, 0.5 - sl[..., m]) for m in range(N_MAT)})
    hf = hfin_from_frac(f)
    out["markers"] = {k: float(hf[k]) for k in ("z0", "z_act", "z_sti", "d_act", "d_sti", "h_fin")}
    return out
