"""GAA nanosheet gate Voxel-OCD ML: spectrum (5, W) -> material voxel fractions (48, 32, 32, 5).

Owner: ocd-ml-expert.  Design: reports/gaa_ml_expert.md.  Geometry / profile / metric definitions are
imported from ``ocdvox.gaa_geometry`` (single source of truth); voxelisation and the official profile
extraction come from ``ocdvox.gaa_voxel``.  The contact-hole module ``ocdvox.ml`` is re-used
(spectrum encoder, surrogate, noise model, schedule) but not modified.

Networks (trained jointly, ``train_all``):

    Ev  : voxel encoder      quadrant fractions (B, 48, 16, 16, 5) -> z (zdim)
    D   : voxel decoder      z -> per-slice codes (1D transposed convs along z + learned slice
                             embedding + broadcast z) -> shared per-slice MLP -> logits (B,48,16,16,5)
                             (softmax over materials) + detached aleatoric log-variance head
    Es_k: spectrum encoders  standardized spectrum (5, W) -> z   (k = 1..K deep ensemble)
    F   : forward surrogate  z -> standardized spectrum (5*W)
    P   : baseline           spectrum -> 15 generation parameters in [0, 1] (classic regression)

Physics built in:
  * canonical (cell-centred) position only (0th-order reflection is translation invariant);
  * x and y mirror symmetry: only the corner quadrant [iy<16, ix<16] is predicted, the full cell is
    an exact mirror (``quadrant_to_full``);  ix = 15 / iy = 15 touch the gate / stack centre lines;
  * sub-wavelength: unobservable detail is expressed as ``frac_std`` (ensemble + aleatoric).

Loss (per step):
    L = CE(D(Ev(V)+eps), V) + w_prof * Lprof(D(Ev(V)+eps), V)          auto-encoder
      + CE(D(Es_k(S+n)), V) + w_prof * Lprof(...)                       end-to-end (random head/sample)
      + w_match ||Es_k(S+n) - sg(Ev(V))||^2 + w_F ||F(Ev(V)+eps) - S||^2
      + w_ale NLL_ale + w_param ||P(S+n) - p||^2 + z_l2 ||Ev(V)||^2
  Lprof = mean squared error [nm^2] of the *differentiable* profile (``profile_torch``): the extraction
  recipe of reports/logic_expert.md sect. 4 written in torch on the quadrant, in area form
  (width x (1 - a_u), si_c*DZ, a_u*DZ) so that it is linear in the fractions except for the clip of
  the gate-material row; these are exactly the quantities the logic metrics integrate.

Prediction post-processing (``clean_frac``): small SiGe fractions (< sige_min, tuned on val) are moved
to air.  Air + SiGe together form the gate cavity, so this changes res_c only and never lg_c.

The surrogate residual is NOT a success criterion: closure must be checked with RCWA
(ocdvox.gaa_spectra.simulate_spectrum).
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ocdvox import gaa_geometry as G
from ocdvox.ml import SpecEncoder, Surrogate, _jsonable, _lr_at, make_noise_fn, pick_device, set_seed

# --------------------------------------------------------------------------- constants
MATERIALS = G.MATERIALS
NMAT = len(MATERIALS)
AIR, SI, SIO2, SIN, SIGE = 0, 1, 2, 3, 4
NZ, NY, NX = G.NZ, G.NY, G.NX
QY, QX = NY // 2, NX // 2
DZ, DXV, DYV = G.DZ, G.DXV, G.DYV
N_PARAMS = G.N_PARAMS
PARAM_NAMES = G.PARAM_NAMES
NCH = 5
MODEL_FILE = "gaa_ml.pt"
STATS_FILE = "gaa_ml_stats.json"
PROF_T_KEYS = ("lgA", "ispA", "wA", "resA", "lteA", "speA", "siA", "auA")  # torch area-form profile
GAA_GRID = dict(nz=NZ, qy=QY, qx=QX, nmat=NMAT)   # default grid of the generalised networks


def _gv():
    try:
        from ocdvox import gaa_voxel
        return gaa_voxel
    except Exception:  # pragma: no cover
        return None


# --------------------------------------------------------------------------- symmetry
def symmetrize(frac):
    """Project (..., NY, NX, M) onto the x/y mirror-symmetric subspace."""
    if isinstance(frac, torch.Tensor):
        fl = lambda a, d: torch.flip(a, dims=d)  # noqa: E731
    else:
        fl = lambda a, d: np.flip(a, axis=d)  # noqa: E731
    return 0.25 * (frac + fl(frac, (-2,)) + fl(frac, (-3,)) + fl(frac, (-3, -2)))


def full_to_quadrant(frac):
    """(..., NZ, NY, NX, M) -> corner quadrant (..., NZ, QY, QX, M) (no symmetrisation)."""
    return frac[..., :QY, :QX, :]


def quadrant_to_full(q):
    """Exact x/y mirror: (..., NZ, QY, QX, M) -> (..., NZ, NY, NX, M)."""
    if isinstance(q, torch.Tensor):
        qx = torch.cat([q, torch.flip(q, dims=(-2,))], dim=-2)
        return torch.cat([qx, torch.flip(qx, dims=(-3,))], dim=-3)
    qx = np.concatenate([q, q[..., ::-1, :]], axis=-2)
    return np.concatenate([qx, qx[..., ::-1, :, :]], axis=-3)


# --------------------------------------------------------------------------- profile (differentiable)
def profile_torch(q: torch.Tensor) -> dict:
    """Differentiable profile in area form from quadrant fractions q (B, NZ, QY, QX, 5).

    Same recipe as gaa_voxel.extract_profile (reports/logic_expert.md sect. 4), multiplied by the
    below-ILD fraction (1 - a_u) so that no division is needed (all in nm per slice):
      auA = a_u*DZ, lgA = lg_c(1-a_u), ispA = isp_c(1-a_u), wA, resA, lteA, speA likewise, siA = si_c*DZ.
    Row iy = QY-1 is the stack centre line, row 0 the cell edge between stacks; col ix = QX-1 the gate
    centre line, col 0 the S/D column.
    """
    a_u = q[:, :, QY - 1, 0, AIR]                                    # (B,NZ)
    one = 1.0 - a_u
    rc = q[:, :, QY - 1, :, :]                                       # (B,NZ,QX,5) stack-centre row
    re = q[:, :, 0, :, :]                                            # cell-edge row
    cc = q[:, :, :, QX - 1, :]                                       # (B,NZ,QY,5) gate-centre column
    g = rc[..., AIR] + rc[..., SIGE]
    lo = torch.zeros_like(g)
    hi = one[..., None].expand_as(g)
    lgA = 2.0 * DXV * torch.minimum(torch.maximum(g - a_u[..., None], lo), hi).sum(-1)
    lteA = 2.0 * DXV * torch.minimum(torch.maximum(re[..., AIR] - a_u[..., None], lo), hi).sum(-1)
    return dict(
        lgA=lgA, ispA=DXV * rc[..., SIN].sum(-1), wA=2.0 * DYV * cc[..., SI].sum(-1),
        resA=2.0 * DYV * cc[..., SIGE].sum(-1), lteA=lteA, speA=DXV * re[..., SIN].sum(-1),
        siA=DZ * q[:, :, QY - 1, QX - 1, SI], auA=DZ * a_u,
    )


def profile_loss(qp: torch.Tensor, qt: torch.Tensor, w: dict | None = None):
    """Mean squared profile error [nm^2] averaged over keys (weights w per key, default 1)."""
    pp, pt = profile_torch(qp), profile_torch(qt)
    tot, ws = 0.0, 0.0
    for k in PROF_T_KEYS:
        wk = 1.0 if w is None else w.get(k, 1.0)
        tot = tot + wk * ((pp[k] - pt[k]) ** 2).mean()
        ws += wk
    return tot / ws


def extract_profile_quadrant(q: np.ndarray) -> list[dict]:
    """Numpy batch version of the official recipe on quadrants (n, NZ, QY, QX, 5) -> list of profile
    dicts with the keys of gaa_voxel.extract_profile.  Used for fast monitoring; final evaluation uses
    gaa_voxel.extract_profile on the full grid (SPEC G1).  Checked equal in the test script."""
    q = np.asarray(q, np.float64)
    if q.ndim == 4:
        q = q[None]
    with torch.no_grad():
        pt = {k: v.numpy() for k, v in profile_torch(torch.from_numpy(q)).items()}
    e = G.z_edges()
    dz = e[:-1] - e[1:]
    a_u = pt["auA"] / DZ
    one = 1.0 - a_u
    ok = one >= 1e-3
    out = []
    for i in range(q.shape[0]):
        d = dict(z_edges=e, z=0.5 * (e[:-1] + e[1:]), a_u=a_u[i])
        for key, src in (("lg_c", "lgA"), ("isp_c", "ispA"), ("w_c", "wA"), ("res_c", "resA"),
                         ("lt_e", "lteA"), ("sp_e", "speA")):
            with np.errstate(invalid="ignore", divide="ignore"):
                d[key] = np.where(ok[i], pt[src][i] / np.maximum(one[i], 1e-12), np.nan)
        d["si_c"] = pt["siA"][i] / DZ
        d["valid"] = a_u[i] < 0.5
        d["top_z"] = float(e[0] - (a_u[i] * dz).sum())
        out.append(d)
    return out


# --------------------------------------------------------------------------- clean-up / metrics
def clean_frac(frac, sige_min: float = 0.0):
    """Post-process a *predicted* frac (..., NY|QY, NX|QX, 5): SiGe fractions below sige_min are moved
    to air (both are gate cavity -> lg_c unchanged; removes false residual-SiGe detections), clip to
    [0,1] and renormalise.  sige_min = 0 -> only renormalisation."""
    f = np.array(frac, dtype=np.float32, copy=True)
    if sige_min > 0:
        s = f[..., SIGE]
        m = s < sige_min
        f[..., AIR] += np.where(m, s, 0.0)
        f[..., SIGE] = np.where(m, 0.0, s)
    np.clip(f, 0.0, 1.0, out=f)
    f /= np.maximum(f.sum(-1, keepdims=True), 1e-12)
    return f


# Metric names, limits and sets come from gaa_geometry (SPEC G6: Lg_gap_mean, tisp_mean, dLg_tb,
# CONTROL_LIMITS_L0 / _L1, KEY_METRICS = A1+A2 observable, WEAK_METRICS = B weakly observable).
METRICS_ALL = tuple(G.METRIC_NAMES)
LIMITS_L0 = getattr(G, "CONTROL_LIMITS_L0", G.CONTROL_LIMITS)
LIMITS_L1 = getattr(G, "CONTROL_LIMITS_L1", LIMITS_L0)
REPORT_METRICS = tuple(dict.fromkeys(tuple(G.KEY_METRICS) + tuple(getattr(G, "WEAK_METRICS", ()))))


def _add_derived(m: dict) -> dict:
    """Fill G6 derived metrics only if an older gaa_geometry did not provide them."""
    if "Lg_gap_mean" not in m:
        m["Lg_gap_mean"] = np.mean([m["Lg_gap1"], m["Lg_gap2"], m["Lg_gap3"]], axis=0)
    if "tisp_mean" not in m:
        m["tisp_mean"] = np.mean([m["tisp_gap1"], m["tisp_gap2"], m["tisp_gap3"]], axis=0)
    if "dLg_tb" not in m:
        m["dLg_tb"] = np.asarray(m["Lg_gap1"]) - np.asarray(m["Lg_gap3"])
    return m


def metrics_from_quadrants(q: np.ndarray, official: bool = True) -> dict:
    """Logic metrics for a batch of quadrant fracs (n, NZ, QY, QX, 5) -> {metric: (n,)} incl. 'ok'.
    official=True: gaa_voxel.extract_profile on the mirrored full grid (SPEC G1);
    False: fast numpy quadrant recipe (identical up to float rounding)."""
    gv = _gv()
    q = np.asarray(q)
    if official and gv is not None:
        profs = [gv.extract_profile(quadrant_to_full(q[i]).astype(np.float32)) for i in range(q.shape[0])]
    else:
        profs = extract_profile_quadrant(q)
    return _add_derived(G.logic_metrics_batch(profs))


def true_metrics_batch(P: np.ndarray) -> dict:
    ms = [G.true_metrics(p) for p in np.asarray(P, np.float64)]
    keys = list(G.METRIC_NAMES) + ["ok"]
    return _add_derived({k: np.array([m.get(k, np.nan) for m in ms], dtype=np.float64) for k in keys})


def metric_errors(pred: dict, true: dict, names=None, limits0: dict | None = None, limits1: dict | None = None) -> dict:
    """Per metric: n, bias, rmse, max|e|, s3 = 3*RMS (bias included), limit / ratio = s3/limit (L0 control
    limits, SPEC G6) and limit_L1 / ratio_L1.  Samples where either side is not ok / not finite are
    excluded and counted.  limits0 / limits1 override the GAA L0 / L1 limits (other structures)."""
    names = names or [k for k in METRICS_ALL if k not in ("z_ts", "z_ild")]
    L0 = LIMITS_L0 if limits0 is None else limits0
    L1 = (LIMITS_L1 if limits0 is None else limits0) if limits1 is None else limits1
    okm = np.asarray(pred["ok"], bool) & np.asarray(true["ok"], bool)
    out = dict(n=int(len(okm)), ok_rate_pred=float(np.mean(np.asarray(pred["ok"], bool))),
               ok_rate_both=float(np.mean(okm)), metrics={})
    for k in names:
        a, b = np.asarray(pred[k], np.float64), np.asarray(true[k], np.float64)
        m = okm & np.isfinite(a) & np.isfinite(b)
        if not m.any():
            out["metrics"][k] = dict(n=0)
            continue
        e = a[m] - b[m]
        rms = float(np.sqrt(np.mean(e ** 2)))
        lim = L0.get(k, float("nan"))
        l1 = L1.get(k, float("nan"))
        out["metrics"][k] = dict(n=int(m.sum()), bias=float(e.mean()), rmse=rms, maxabs=float(np.abs(e).max()),
                                 p99=float(np.percentile(np.abs(e), 99)), s3=3 * rms, limit=lim,
                                 ratio=3 * rms / lim if lim == lim else float("nan"),
                                 limit_L1=l1, ratio_L1=3 * rms / l1 if l1 == l1 else float("nan"))
    return out


def format_metric_table(err: dict, names=None) -> str:
    names = names or list(err["metrics"].keys())
    lines = [f"{'metric':12s} {'n':>5s} {'bias':>8s} {'rmse':>8s} {'3*rms':>8s} {'max':>8s} {'limit':>6s} {'ratio':>6s}"]
    for k in names:
        d = err["metrics"].get(k, {})
        if not d.get("n"):
            lines.append(f"{k:12s}     0")
            continue
        lines.append(f"{k:12s} {d['n']:5d} {d['bias']:8.4f} {d['rmse']:8.4f} {d['s3']:8.4f} {d['maxabs']:8.4f}"
                     f" {d['limit']:6.2f} {d['ratio']:6.3f}")
    lines.append(f"ok_rate(pred) {err['ok_rate_pred']:.3f}  ok_rate(both) {err['ok_rate_both']:.3f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- params
def project_params(p: np.ndarray) -> np.ndarray:
    """Map a regressed parameter vector to a valid one (for voxelisation of the baseline): clip to
    [PARAM_LO, PARAM_HI], res_w <= w_sh - RES_MARGIN, then (if still invalid) bisect toward NOMINAL."""
    p = np.clip(np.asarray(p, np.float64), G.PARAM_LO, G.PARAM_HI)
    p[14] = float(np.clip(p[14], 0.0, max(p[2] - G.RES_MARGIN, 0.0)))
    if G.constraint_ok(p[None])[0]:
        return p
    lo, hi = 0.0, 1.0  # t = weight of p
    nom = G.NOMINAL.astype(np.float64)
    for _ in range(30):
        t = 0.5 * (lo + hi)
        if G.constraint_ok((nom + t * (p - nom))[None])[0]:
            lo = t
        else:
            hi = t
    return nom + lo * (p - nom)


# --------------------------------------------------------------------------- data
def load_db(db: str = "data/gaa/db.npz", vox: str = "data/gaa/voxels.npy", max_n: int | None = None,
            chunk: int = 256, verbose: bool = True, grid: dict | None = None, n_params: int | None = None) -> dict:
    """Load the GAA DB.  voxels.npy (uint8 (N,48,32,32,5) = frac*255) is read as a memmap in chunks;
    only the corner quadrant is kept, still uint8: (N,48,16,16,5) = 61 kB/sample (4000 -> 246 MB,
    vs 0.98 GB full uint8 or 3.9 GB full float32).  Mirror asymmetry of the stored voxels is measured
    (should be 0: voxelize is bit-exactly symmetric).  grid = dict(nz, qy, qx, nmat), n_params: other
    structures (default GAA)."""
    g = grid or GAA_GRID
    NZ_, QY_, QX_, NMAT_ = g["nz"], g["qy"], g["qx"], g["nmat"]
    NP_ = N_PARAMS if n_params is None else int(n_params)
    d = np.load(db, allow_pickle=False)
    spectra = np.asarray(d["spectra"], np.float32)
    params = np.asarray(d["params"], np.float32)
    split = np.asarray(d["split"]).astype(np.int8)
    wl = np.asarray(d["wavelengths"], np.float64) if "wavelengths" in d.files else None
    V = np.load(vox, mmap_mode="r")
    n = spectra.shape[0] if max_n is None else min(spectra.shape[0], int(max_n))
    if V.shape[0] < n or tuple(V.shape[1:]) != (NZ_, 2 * QY_, 2 * QX_, NMAT_):
        raise ValueError(f"voxels shape {V.shape} incompatible with N={n}, grid {(NZ_, 2 * QY_, 2 * QX_, NMAT_)}")
    if V.dtype != np.uint8:
        raise ValueError(f"voxels must be uint8, got {V.dtype}")
    if params.shape[1] != NP_:
        raise ValueError(f"params must be (N,{NP_}), got {params.shape}")
    vq = np.empty((n, NZ_, QY_, QX_, NMAT_), np.uint8)
    asym = 0
    t0 = time.time()
    for i in range(0, n, chunk):
        f = np.asarray(V[i:min(i + chunk, n)])
        a = f.astype(np.int16)
        asym = max(asym, int(np.abs(a - a[..., ::-1, :]).max()), int(np.abs(a - a[..., ::-1, :, :]).max()))
        vq[i:i + len(f)] = f[..., :QY_, :QX_, :]
    if verbose:
        print(f"[load_db] N={n}  splits={np.bincount(split[:n], minlength=3).tolist()}  "
              f"max mirror asymmetry={asym}/255  quadrant uint8 {vq.nbytes / 1e6:.0f} MB  ({time.time() - t0:.1f}s)",
              flush=True)
    return dict(spectra=spectra[:n], params=params[:n], split=split[:n], wavelengths=wl, vq=vq,
                max_asym=asym / 255.0, n=n)


def u8_to_frac(v: torch.Tensor) -> torch.Tensor:
    """uint8 frac*255 -> float32 fractions renormalised to sum 1 (rounding leaves |sum-1| <= ~0.01)."""
    f = v.float() / 255.0
    return f / f.sum(-1, keepdim=True).clamp_min(1e-6)


# --------------------------------------------------------------------------- networks
class VoxEncoder(nn.Module):
    """Voxel encoder, full z resolution.  Per slice: [shared MLP code of the whole quadrant slice (5*16*16),
    the centre-row / cell-edge-row / gate-centre-column material profiles (3 x 16 x 5) and the 8 area-form
    profile values of ``profile_torch``] -> per-slice linear -> c_slice; the (NZ x c_slice) map is flattened
    (no z pooling: sheet/gap interfaces and per-gap inner-spacer widths live at single-slice scale) -> MLP -> z.

    Design note (reports/gaa_ml_expert.md sect. 3): with a free latent the AE floor stalled at Lg_gap rmse
    ~0.8-1 nm (also on train) while a decoder fed with the *true parameters* reached ~0.1 nm in the same
    steps, i.e. the latent, not the decoder, limited the precision.  The centre-line inputs and the
    un-pooled z axis helped little; anchoring the latent with a linear head to the generation parameters
    (cfg.w_zsup) brought the floor to ~0.15 nm."""

    def __init__(self, zdim: int, code: int = 64, hidden: int = 512, c_slice: int = 48, fc: int = 768,
                 norm: bool = False, grid: dict | None = None, profile_fn=None, prof_keys=None,
                 prof_scale: float = 5.0, edge_col: bool = False):
        """grid = dict(nz, qy, qx, nmat) (default: GAA), profile_fn(q) -> {key: (B,nz)} differentiable profile
        (default: GAA ``profile_torch`` / PROF_T_KEYS), prof_scale divides the profile inputs, edge_col adds
        the x-edge column (ix = 0) to the centre-line inputs.  Defaults reproduce the GAA model exactly."""
        super().__init__()
        g = grid or GAA_GRID
        self.nz, self.qy, self.qx, self.nmat = g["nz"], g["qy"], g["qx"], g["nmat"]
        self.profile_fn = profile_fn or profile_torch
        self.prof_keys = tuple(prof_keys or PROF_T_KEYS)
        self.prof_scale = float(prof_scale)
        self.edge_col = bool(edge_col)
        # optional batch-normalised latent (tested: worse AE floor at equal steps -> off by default)
        self.norm = nn.BatchNorm1d(zdim, affine=False, momentum=0.01) if norm else nn.Identity()
        self.slice = nn.Sequential(nn.Linear(self.nmat * self.qy * self.qx, hidden), nn.GELU(), nn.Linear(hidden, code),
                                   nn.GELU())
        n_lines = 2 * self.qx * self.nmat + (2 if edge_col else 1) * self.qy * self.nmat + len(self.prof_keys)
        self.mix = nn.Sequential(nn.Linear(code + n_lines, c_slice), nn.GELU())
        self.fc = nn.Sequential(nn.Linear(self.nz * c_slice, fc), nn.GELU(), nn.Linear(fc, fc // 2), nn.GELU(),
                                nn.Linear(fc // 2, zdim))

    def forward(self, q):  # (B,NZ,QY,QX,M)
        B, nz, qy, qx = q.shape[0], self.nz, self.qy, self.qx
        h = self.slice(q.reshape(B * nz, -1)).view(B, nz, -1)
        pr = self.profile_fn(q)
        cols = [q[:, :, qy - 1].flatten(2), q[:, :, 0].flatten(2), q[:, :, :, qx - 1].flatten(2)]
        if self.edge_col:
            cols.append(q[:, :, :, 0].flatten(2))
        lines = torch.cat(cols + [torch.stack([pr[k] for k in self.prof_keys], -1) / self.prof_scale], -1)
        return self.norm(self.fc(self.mix(torch.cat([h, lines], -1)).flatten(1)))


class VoxDecoder(nn.Module):
    """z -> (ch, 12) -> 2 transposed convs (12 -> 48 slices) -> per-slice code; the shared per-slice MLP
    also sees a learned slice embedding and the latent itself (global FiLM-like access, needed to place
    sheet/gap interfaces at sub-slice precision) -> per-slice output head:

      mode="dense": free logits (QY*QX*5) -> softmax over materials.
      mode="band" : row-prototype mixture  frac[iy,ix,m] = sum_r Y[iy,r] X[r,ix,m]  with Y (QY,R) a
                    softmax over r (row composition) and X (R,QX,5) a softmax over materials (x profile of
                    row type r).  Gate lines run along y, so each slice of the quadrant consists of a few
                    row types (between stacks / stack / SiGe core) mixed by partial y coverage: the true
                    voxel slices have numerical rank <= 4 (SVD check, reports/gaa_ml_expert.md), so R = 4-6
                    is exact for this geometry family while removing ~4x of the output freedom.
                    Returned "logits" = log(frac) (softmax(log frac) = frac).
      mode="raster": differentiable rasteriser of a rectilinear slice layout: R row prototypes, each a
                    sequence of S x-strips from the gate centre outwards (strip widths = softmax * PX/2,
                    strip material = softmax over materials), and T y-bands from the stack centre outwards
                    (widths = softmax * PY/2) each holding a mixture of the R prototypes (the mixture also
                    carries sub-slice z interfaces).  Voxel fractions are exact overlap lengths of strips
                    / bands with the voxel intervals, so edge positions are continuous outputs and partial
                    fractions are exact by construction.  No material order or counts are assumed.

    Aleatoric head on detached features -> log-variance (B,NZ,QY,QX,5)."""

    def __init__(self, zdim: int, code: int = 96, hidden: int = 512, ch: int = 96, pos: int = 16,
                 mode: str = "band", rank: int = 5, strips: int = 4, bands: int = 4, grid: dict | None = None,
                 px: float | None = None, py: float | None = None):
        """grid = dict(nz, qy, qx, nmat) and cell pitches px, py (default: GAA).  nz not divisible by 4: the
        transposed-conv stack produces 4*ceil(nz/4) slices and the first nz are kept."""
        super().__init__()
        g = grid or GAA_GRID
        self.nz, self.qy, self.qx, self.nmat = g["nz"], g["qy"], g["qx"], g["nmat"]
        self.px = float(G.PX if px is None else px)
        self.py = float(G.PY if py is None else py)
        QY, QX, NMAT = self.qy, self.qx, self.nmat  # noqa: N806  (local grid)
        self.mode, self.rank, self.strips, self.bands = mode, int(rank), int(strips), int(bands)
        self.nz0 = -(-self.nz // 4)
        self.ch = ch
        self.fc = nn.Sequential(nn.Linear(zdim, 512), nn.GELU(), nn.Linear(512, ch * self.nz0), nn.GELU())
        self.zup = nn.Sequential(
            nn.ConvTranspose1d(ch, ch, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(ch, ch, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(ch, code, 3, padding=1), nn.GELU(),
        )
        self.pos = nn.Parameter(0.1 * torch.randn(self.nz, pos))
        self.sl = nn.Sequential(nn.Linear(code + pos + zdim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                nn.Linear(hidden, hidden), nn.GELU())
        if mode == "band":
            self.head_y = nn.Linear(hidden, QY * self.rank)
            self.head_x = nn.Linear(hidden, self.rank * QX * NMAT)
        elif mode == "raster":
            R, S, T = self.rank, self.strips, self.bands
            self.head_r = nn.Linear(hidden, R * S + R * S * NMAT + T + T * R)
            # voxel intervals measured from the centre lines (quadrant index 0 = cell edge)
            xl = (QX - 1 - torch.arange(QX, dtype=torch.float32)) * (0.5 * self.px / QX)
            yl = (QY - 1 - torch.arange(QY, dtype=torch.float32)) * (0.5 * self.py / QY)
            self.register_buffer("_xl", xl, persistent=False)
            self.register_buffer("_yl", yl, persistent=False)
        elif mode == "dense":
            self.head = nn.Linear(hidden, QY * QX * NMAT)
        else:
            raise ValueError(f"unknown decoder mode {mode!r}")
        self.ale = nn.Sequential(nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, QY * QX * NMAT))

    @staticmethod
    def _coverage(edges, lo, d):
        """edges (N,K,S) cumulative strip ends (start 0), voxel lower bounds lo (V,), voxel size d ->
        coverage (N,K,S,V) = |[e_{s-1}, e_s] & [lo, lo+d]| / d."""
        e1 = edges[..., None]
        e0 = torch.cat([torch.zeros_like(edges[..., :1]), edges[..., :-1]], -1)[..., None]
        return (torch.minimum(e1, lo + d) - torch.maximum(e0, lo)).clamp_min(0.0) / d

    def _raster(self, o):
        n = o.shape[0]
        R, S, T = self.rank, self.strips, self.bands
        NMAT, px, py = self.nmat, self.px, self.py  # noqa: N806
        DXV, DYV = 0.5 * px / self.qx, 0.5 * py / self.qy  # noqa: N806
        i = 0
        wl = o[:, i:i + R * S].view(n, R, S); i += R * S
        ml = o[:, i:i + R * S * NMAT].view(n, R, S, NMAT); i += R * S * NMAT
        bl = o[:, i:i + T].view(n, 1, T); i += T
        al = o[:, i:i + T * R].view(n, T, R)
        xe = torch.cumsum(wl.softmax(-1), -1) * (0.5 * px)                       # (n,R,S)
        xe = torch.cat([xe[..., :-1], torch.full_like(xe[..., -1:], 0.5 * px + 1.0)], -1)
        cx = self._coverage(xe, self._xl, DXV)                                   # (n,R,S,QX)
        X = torch.einsum("nrsx,nrsm->nrxm", cx, ml.softmax(-1))                  # (n,R,QX,5)
        ye = torch.cumsum(bl.softmax(-1), -1) * (0.5 * py)                       # (n,1,T)
        ye = torch.cat([ye[..., :-1], torch.full_like(ye[..., -1:], 0.5 * py + 1.0)], -1)
        cy = self._coverage(ye, self._yl, DYV)[:, 0]                             # (n,T,QY)
        Y = torch.einsum("nty,ntr->nyr", cy, al.softmax(-1))                     # (n,QY,R)
        return torch.einsum("nyr,nrxm->nyxm", Y, X)

    def forward(self, z, with_logvar: bool = False):
        B = z.shape[0]
        NZ, QY, QX, NMAT = self.nz, self.qy, self.qx, self.nmat  # noqa: N806
        h = self.zup(self.fc(z).view(B, self.ch, self.nz0)).transpose(1, 2)[:, :NZ]  # (B,NZ,code)
        h = torch.cat([h, self.pos[None].expand(B, -1, -1), z[:, None, :].expand(-1, NZ, -1)], -1)
        h = self.sl(h.reshape(B * NZ, -1))
        if self.mode == "band":
            Y = self.head_y(h).view(B * NZ, QY, self.rank).softmax(-1)
            X = self.head_x(h).view(B * NZ, self.rank, QX * NMAT).view(B * NZ, self.rank, QX, NMAT).softmax(-1)
            fr = torch.einsum("nyr,nrxm->nyxm", Y, X)
            logits = torch.log(fr.clamp_min(1e-10)).view(B, NZ, QY, QX, NMAT)
        elif self.mode == "raster":
            fr = self._raster(self.head_r(h))
            logits = torch.log(fr.clamp_min(1e-10)).view(B, NZ, QY, QX, NMAT)
        else:
            logits = self.head(h).view(B, NZ, QY, QX, NMAT)
        if not with_logvar:
            return logits
        return logits, self.ale(h.detach()).view(B, NZ, QY, QX, NMAT).clamp(-14.0, math.log(0.25))


class EnsembleSpecEncoder(nn.Module):
    """K independent spectrum encoders (deep ensemble) evaluated in one pass: same architecture as
    ml.SpecEncoder (1D CNN over wavelength + raw skip -> MLP) with grouped convolutions (groups=K) and
    batched per-head linear layers -> K x fewer kernel launches (MPS dispatch-bound).  -> (K,B,out)."""

    def __init__(self, K: int, out_dim: int, n_wl: int = 49, width: int = 64, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.K, self.width = K, width
        self.conv = nn.Sequential(
            nn.Conv1d(K * NCH, K * width, 5, padding=2, groups=K), nn.GELU(),
            nn.Conv1d(K * width, K * width, 5, padding=2, groups=K), nn.GELU(),
            nn.Conv1d(K * width, K * 2 * width, 3, stride=2, padding=1, groups=K), nn.GELU(),
            nn.Conv1d(K * 2 * width, K * width, 3, padding=1, groups=K), nn.GELU(),
        )
        with torch.no_grad():
            nflat = self.conv(torch.zeros(1, K * NCH, n_wl)).shape[-1] * width
        dims = [nflat + NCH * n_wl, hidden, hidden, out_dim]
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        for i, o in zip(dims[:-1], dims[1:]):
            bound = 1.0 / math.sqrt(i)
            self.W.append(nn.Parameter(torch.empty(K, i, o).uniform_(-bound, bound)))
            self.b.append(nn.Parameter(torch.empty(K, 1, o).uniform_(-bound, bound)))
        self.drop = nn.Dropout(dropout)

    def forward(self, s):  # (B,5,W) standardized -> (K,B,out)
        B = s.shape[0]
        h = self.conv(s.repeat(1, self.K, 1))                                   # (B,K*w,W')
        h = h.view(B, self.K, -1).transpose(0, 1)                               # (K,B,w*W')
        x = torch.cat([h, s.flatten(1)[None].expand(self.K, -1, -1)], -1)
        n = len(self.W)
        for j in range(n):
            x = torch.baddbmm(self.b[j], x, self.W[j])
            if j < n - 1:
                x = self.drop(Fn.gelu(x))
        return x


def soft_ce(logits: torch.Tensor, target: torch.Tensor):
    """Soft cross-entropy over the material axis (last); returns (ce, kl = ce - H(target))."""
    logp = Fn.log_softmax(logits, dim=-1)
    ce = -(target * logp).sum(-1).mean()
    ent = -(target * torch.log(target.clamp_min(1e-8))).sum(-1).mean()
    return ce, (ce - ent).detach()


@dataclass
class Config:
    zdim: int = 24
    decoder: str = "band"           # "band" (row-prototype mixture) | "raster" (strip/band rasteriser) | "dense"
    dec_rank: int = 5               # row prototypes per slice (band, raster)
    dec_strips: int = 4             # x strips per prototype (raster)
    dec_bands: int = 4              # y bands (raster)
    n_heads: int = 4
    code: int = 96
    hidden: int = 512
    spec_width: int = 64
    spec_hidden: int = 256
    dropout: float = 0.1
    epochs: int = 600              # max epochs of stage A (auto-encoder)
    epochs_enc: int = 400          # max epochs of stage B (encoders -> frozen latents)
    epochs_e2e: int = 200          # max epochs of stage C (end-to-end through frozen decoder)
    stage_frac: tuple = (0.6, 0.12, 0.28)   # time-budget split A/B/C (unused time rolls over)
    lr_e2e_mult: float = 0.3
    batch: int = 64
    lr: float = 1.5e-3
    wd: float = 1e-4
    warmup_frac: float = 0.03
    noise_level: float = 1.0
    w_ae: float = 1.0
    w_vox: float = 1.0
    w_prof: float = 0.3
    w_mse: float = 0.0
    w_match: float = 1.0
    w_F: float = 0.2
    w_zsup: float = 1.0            # latent anchoring: linear head z -> generation params (normalised to [-1,1])
    w_ale: float = 0.05
    w_param: float = 1.0
    z_noise: float = 0.02
    z_l2: float = 1e-3
    refine_steps: int = 60
    refine_lr: float = 0.1
    refine_lam: float = 1.0
    sige_min: float = 0.05         # default; re-tuned on val after training
    seed: int = 0
    torch_threads: int = 2          # CPU threads (0 = torch default)
    time_budget_s: float = 1320.0
    eval_n: int = 400               # val/test samples for the final logic-metric evaluation
    monitor_every: int = 10         # epochs between logic-metric monitoring (64 val samples, fast recipe)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class GAAModel(nn.Module):
    """All sub-networks + normalisation statistics; ``predict`` is the public API.

    Structure hooks (class attributes / methods) so that other structures (ocdvox.dram_ml.DRAMModel)
    re-use the networks, ``train_all``, calibration and evaluation: geom, config_cls, MODEL_FILE,
    STATS_FILE, GRID, MATERIALS_, REPORT_METRICS, MONITOR_KEYS, METRIC_NAMES, _make_ev, _make_dec,
    profile_loss, clean, metrics_from_quadrants, true_metrics_batch, metric_errors, tune_post,
    project_params, voxelize_batch, load_db.  The defaults below are the GAA behaviour (unchanged)."""
    geom = G
    config_cls = Config
    MODEL_FILE = MODEL_FILE
    STATS_FILE = STATS_FILE
    DEFAULT_DIR = "models/gaa/"
    GRID = GAA_GRID
    MATERIALS_ = MATERIALS
    REPORT_METRICS = REPORT_METRICS
    MONITOR_KEYS = ("Lg_gap2", "Lg_top5", "cd_mid", "tisp_gap2", "t_sh2", "W_sh2", "res_w", "swa")
    METRIC_NAMES = tuple(G.METRIC_NAMES)

    def __init__(self, cfg: Config | None = None, n_wl: int = 49):
        super().__init__()
        self.cfg = cfg or self.config_cls()
        c = self.cfg
        self.n_wl = n_wl
        npar = self.geom.N_PARAMS
        self.ev = self._make_ev(c)
        self.dec = self._make_dec(c)
        self.enc = EnsembleSpecEncoder(c.n_heads, c.zdim, n_wl, c.spec_width, c.spec_hidden, c.dropout)
        self.K = c.n_heads
        self.F = Surrogate(c.zdim, n_wl, c.spec_hidden)
        self.zhead = nn.Linear(c.zdim, npar)   # latent anchoring head (stage A), also params_z output
        self.preg = SpecEncoder(npar, n_wl, c.spec_width, c.spec_hidden, c.dropout)
        self.register_buffer("mu", torch.zeros(NCH, n_wl))
        self.register_buffer("sd", torch.ones(NCH, 1))
        self.register_buffer("sig_noise", torch.ones(NCH * n_wl))
        self.register_buffer("sig_F", torch.zeros(NCH * n_wl))
        self.register_buffer("sig_z", torch.ones(c.zdim))
        self.register_buffer("ale_scale", torch.ones(()))
        self.register_buffer("plo", torch.tensor(self.geom.PARAM_LO, dtype=torch.float32))
        self.register_buffer("phi", torch.tensor(self.geom.PARAM_HI, dtype=torch.float32))
        self.sige_min = float(c.sige_min)
        self.meta = {}

    # ---- structure hooks (GAA defaults)
    def _make_ev(self, c):
        return VoxEncoder(c.zdim, 64, c.hidden)

    def _make_dec(self, c):
        return VoxDecoder(c.zdim, c.code, c.hidden, mode=c.decoder, rank=c.dec_rank, strips=c.dec_strips,
                          bands=c.dec_bands)

    def profile_loss(self, qp, qt):
        return profile_loss(qp, qt)

    def clean(self, q):
        return clean_frac(q, self.sige_min)

    def metrics_from_quadrants(self, q, official: bool = True):
        return metrics_from_quadrants(q, official)

    def true_metrics_batch(self, P):
        return true_metrics_batch(P)

    def metric_errors(self, pred, true, names=None):
        return metric_errors(pred, true, names)

    def tune_post(self, q, P):
        """Validation tuning of the prediction post-processing (GAA: SiGe clean threshold)."""
        return tune_sige(self, q, P)

    def project_params(self, p):
        return project_params(p)

    def voxelize_batch(self, P):
        gv = _gv()
        return None if gv is None else np.asarray(gv.voxelize_batch(P))

    @classmethod
    def load_db(cls, db, vox, max_n=None, verbose=True):
        return load_db(db, vox, max_n=max_n, verbose=verbose)

    @property
    def device(self):
        return self.mu.device

    def standardize(self, spec):
        return (spec - self.mu) / self.sd

    def encode_spectra(self, s_std):
        return self.enc(s_std)  # (K,B,zdim)

    def decode(self, z, with_logvar: bool = False):
        """z (B,zdim) -> quadrant fractions (B,NZ,QY,QX,5) [, aleatoric variance]."""
        if with_logvar:
            lg, lv = self.dec(z, True)
            return lg.softmax(-1), self.ale_scale * lv.exp()
        return self.dec(z).softmax(-1)

    def autoencode(self, q):
        """Reconstruction of quadrant fractions through the voxel auto-encoder (floor diagnostics)."""
        return self.decode(self.ev(q))

    def weights_W(self):
        return 1.0 / (self.sig_noise ** 2 + self.sig_F ** 2)

    def refine_latent(self, s_std_flat, z0, steps=None, lam=None, lr=None):
        """MAP refinement z* = argmin 1/2||F(z)-S||^2_W + lam/2||(z-z0)/sig_z||^2 (per head).
        Returns (z_best, chi2_0, chi2_best) with chi2 = mean(r^2 W)."""
        steps = self.cfg.refine_steps if steps is None else steps
        lam = self.cfg.refine_lam if lam is None else lam
        lr = self.cfg.refine_lr if lr is None else lr
        W, sz = self.weights_W(), self.sig_z
        req = [p.requires_grad for p in self.F.parameters()]
        for p in self.F.parameters():
            p.requires_grad_(False)
        delta = torch.zeros_like(z0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)

        def obj(d):
            r = self.F(z0 + d * sz) - s_std_flat
            return 0.5 * (r * r * W).sum(-1) + 0.5 * lam * (d * d).sum(-1), (r * r * W).mean(-1)

        with torch.enable_grad():
            J0, chi0 = (t.detach() for t in obj(delta))
            bJ, bd, bc = J0.clone(), delta.detach().clone(), chi0.clone()
            for it in range(steps + 1):
                J, chi = obj(delta)
                with torch.no_grad():
                    better = J < bJ
                    bJ = torch.where(better, J, bJ)
                    bc = torch.where(better, chi, bc)
                    bd = torch.where(better[..., None], delta.detach(), bd)
                if it == steps:
                    break
                opt.zero_grad()
                J.sum().backward()
                opt.step()
        for p, r in zip(self.F.parameters(), req):
            p.requires_grad_(r)
        return (z0 + bd * sz).detach(), chi0, bc

    @torch.no_grad()
    def predict(self, spectra, refine: bool = False, clean: bool = True, batch: int = 128,
                return_quadrant: bool = False, with_metrics: bool = False, steps=None, lam=None) -> dict:
        """spectra (B,5,W) or (5,W), raw measured units.

        Returns numpy dict (shapes for GAA; other structures: their grid / parameter count):
          frac (B,48,32,32,5)  ensemble-mean fractions, exactly mirror symmetric, sum 1; cleaned
                               (SiGe < sige_min -> air) if clean=True (use this for extract_profile)
          frac_raw             same before cleaning
          frac_std             sqrt(ensemble var + calibrated aleatoric var)
          frac_std_epi, frac_std_ale
          params_hat (B,15)    baseline regression (physical units, PARAM_NAMES order; may violate
                               constraints -> use project_params before voxelize)
          params_z (B,15)      generation parameters read linearly from the (refined) ensemble latents via
                               the latent-anchoring head (diagnostic; not the baseline)
          z, z_refined (B,K,zdim), chi2_before/after (B,) surrogate residual (NOT an RCWA closure)
          metrics / metrics_std (if with_metrics): logic metrics of the ensemble mean and the spread of
                               the per-head metrics {name: (B,)}
        """
        self.eval()
        dev = self.device
        S = np.asarray(spectra, np.float32)
        single = S.ndim == 2
        if single:
            S = S[None]
        K = self.K
        keys = ("frac_raw", "frac_std", "frac_std_epi", "frac_std_ale", "params_hat", "params_z", "z", "z_refined",
                "chi2_before", "chi2_after", "heads")
        out = {k: [] for k in keys}
        for i in range(0, S.shape[0], batch):
            s_std = self.standardize(torch.as_tensor(S[i:i + batch], device=dev))
            B = s_std.shape[0]
            z0 = self.encode_spectra(s_std)
            if refine:
                zr, c0, c1 = self.refine_latent(s_std.flatten(1), z0, steps, lam)
            else:
                zr = z0
                r = self.F(z0) - s_std.flatten(1)
                c0 = c1 = (r * r * self.weights_W()).mean(-1)
            fr, av = self.decode(zr.reshape(K * B, -1), with_logvar=True)
            fr = fr.reshape(K, B, *fr.shape[1:])
            av = av.reshape(K, B, *av.shape[1:])
            var_epi = fr.var(0, unbiased=False)
            var_ale = av.mean(0)
            p = torch.sigmoid(self.preg(s_std))
            out["frac_raw"].append(fr.mean(0))
            out["frac_std"].append((var_epi + var_ale).sqrt())
            out["frac_std_epi"].append(var_epi.sqrt())
            out["frac_std_ale"].append(var_ale.sqrt())
            out["params_hat"].append(self.plo + p * (self.phi - self.plo))
            pz = (0.5 * (self.zhead(zr).mean(0) + 1.0)).clamp(0.0, 1.0)
            out["params_z"].append(self.plo + pz * (self.phi - self.plo))
            out["z"].append(z0.transpose(0, 1))
            out["z_refined"].append(zr.transpose(0, 1))
            out["chi2_before"].append(c0.mean(0))
            out["chi2_after"].append(c1.mean(0))
            if with_metrics:
                out["heads"].append(fr.transpose(0, 1))
        res = {k: torch.cat(v).float().cpu().numpy() for k, v in out.items() if v}
        q = res["frac_raw"]
        res["frac"] = self.clean(q) if clean else q
        if with_metrics:
            hq = res.pop("heads")  # (B,K,...)
            m = self.metrics_from_quadrants(res["frac"])
            mh = [self.metrics_from_quadrants(self.clean(hq[:, k]) if clean else hq[:, k]) for k in range(K)]
            res["metrics"] = m
            res["metrics_std"] = {n: np.nanstd(np.stack([x[n] for x in mh]), 0) for n in self.METRIC_NAMES}
        if not return_quadrant:
            for k in ("frac", "frac_raw", "frac_std", "frac_std_epi", "frac_std_ale"):
                res[k] = np.ascontiguousarray(quadrant_to_full(res[k]))
        if single:
            res = {k: (v[0] if isinstance(v, np.ndarray) else {n: a[0] for n, a in v.items()}) for k, v in res.items()}
        return res

    # ---- persistence
    def stats_dict(self) -> dict:
        g = self.GRID
        return dict(config=asdict(self.cfg), n_wl=self.n_wl, materials=self.MATERIALS_,
                    param_names=self.geom.PARAM_NAMES,
                    grid=dict(NZ=g["nz"], NY=2 * g["qy"], NX=2 * g["qx"], QY=g["qy"], QX=g["qx"]), sige_min=self.sige_min,
                    mu=self.mu.cpu().tolist(), sd=self.sd.cpu().flatten().tolist(),
                    sig_noise=self.sig_noise.cpu().tolist(), sig_F=self.sig_F.cpu().tolist(),
                    sig_z=self.sig_z.cpu().tolist(), ale_scale=float(self.ale_scale), meta=self.meta)

    def save(self, out_dir: str = "models/gaa/"):
        os.makedirs(out_dir, exist_ok=True)
        sd = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        torch.save(dict(state_dict=sd, config=asdict(self.cfg), n_wl=self.n_wl, sige_min=self.sige_min),
                   os.path.join(out_dir, self.MODEL_FILE))
        with open(os.path.join(out_dir, self.STATS_FILE), "w") as f:
            json.dump(_jsonable(self.stats_dict()), f, indent=1)

    @classmethod
    def load(cls, out_dir: str = "models/gaa/", device: str = "cpu") -> "GAAModel":
        ck = torch.load(os.path.join(out_dir, cls.MODEL_FILE), map_location="cpu", weights_only=True)
        m = cls(cls.config_cls.from_dict(ck["config"]), ck["n_wl"])
        m.load_state_dict(ck["state_dict"])
        m.sige_min = float(ck.get("sige_min", m.cfg.sige_min))
        p = os.path.join(out_dir, cls.STATS_FILE)
        if os.path.exists(p):
            with open(p) as f:
                m.meta = json.load(f).get("meta", {})
        return m.to(pick_device(device)).eval()


_CACHE = {}


def predict(spectra, model_dir: str = "models/gaa/", device: str = "cpu", **kw) -> dict:
    key = (os.path.abspath(model_dir), device)
    if key not in _CACHE:
        _CACHE[key] = GAAModel.load(model_dir, device)
    return _CACHE[key].predict(spectra, **kw)


# --------------------------------------------------------------------------- noise (on device)
class SpecNoise:
    """Instrument noise of ``ocdvox.spectra`` (SPEC G1: same model as the contact hole) evaluated on the
    device: noise = sigma_white(S) * eps + G(S) @ xi, eps ~ N(0,1) (5,W), xi ~ N(0,1) (8,), with
    sigma_white = spectra._white_sigma and G = spectra.noise_basis precomputed once per DB sample from
    the clean spectrum (exact; the model is linear in the Gaussian draws).  Falls back to the numpy
    ``ml.make_noise_fn`` if those functions are missing."""

    def __init__(self, S_np: np.ndarray, level: float, dev):
        self.dev, self.level = dev, float(level)
        try:
            from ocdvox import spectra as sp
            S = np.asarray(S_np, np.float64)
            self.sig = torch.tensor(sp._white_sigma(S, level), dtype=torch.float32, device=dev)
            self.G = torch.tensor(sp.noise_basis(S, level), dtype=torch.float32, device=dev)
            self.kind = "ocdvox.spectra white+noise_basis (device)"
            self.fallback = None
        except Exception:  # pragma: no cover
            self.fallback = make_noise_fn("auto", 0)
            self.kind = getattr(self.fallback, "kind", "ml.make_noise_fn")

    def __call__(self, idx: torch.Tensor, s: torch.Tensor, gen: torch.Generator | None = None):
        """idx (B,) DB indices (device), s (B,5,W) clean spectra -> noisy spectra."""
        if self.level == 0:
            return s
        if self.fallback is not None:
            return self.fallback(s, self.level)
        B = s.shape[0]
        if gen is None:
            e = torch.randn_like(s)
            xi = torch.randn(B, self.G.shape[-1], device=s.device)
        else:
            e = torch.randn(s.shape, generator=gen).to(s.device)
            xi = torch.randn((B, self.G.shape[-1]), generator=gen).to(s.device)
        return s + self.sig[idx] * e + torch.einsum("bcwk,bk->bcw", self.G[idx], xi)

    def sigma(self, idx: torch.Tensor) -> torch.Tensor:
        """Total per-point 1-sigma (B,5,W)."""
        return (self.sig[idx] ** 2 + (self.G[idx] ** 2).sum(-1)).sqrt()


# --------------------------------------------------------------------------- training
@torch.no_grad()
def _decode_quadrants(model, z, bs=256):
    return torch.cat([model.decode(z[i:i + bs]) for i in range(0, len(z), bs)])


@torch.no_grad()
def _evaluate(model, S_dev, VQ, idx, noise, seed, cfg, dev, bs=128):
    """Cheap validation losses (noisy spectra, fixed noise seed): end-to-end CE/KL/profile MSE, AE
    CE/profile MSE, latent error, surrogate error, baseline param error, soft IoU per material."""
    model.eval()
    K = model.K
    tot = dict(vox=0.0, kl=0.0, prof=0.0, ae_kl=0.0, ae_prof=0.0, zerr=0.0, Ferr=0.0, perr=0.0)
    gen = torch.Generator().manual_seed(seed)
    nm = model.GRID["nmat"]
    mn = torch.zeros(nm, device=dev)
    mx = torch.zeros(nm, device=dev)
    n = 0
    for i in range(0, len(idx), bs):
        b = torch.as_tensor(idx[i:i + bs], device=dev)
        t = u8_to_frac(VQ[b])
        s = S_dev[b]
        s_n = model.standardize(noise(b, s, gen))
        zv = model.ev(t)
        zs = model.encode_spectra(s_n)
        nb = len(b)
        fr = model.decode(zs.reshape(K * nb, -1)).reshape(K, nb, *t.shape[1:]).mean(0)
        ce, kl = soft_ce(torch.log(fr.clamp_min(1e-8)), t)
        fa = model.decode(zv)
        _, kla = soft_ce(torch.log(fa.clamp_min(1e-8)), t)
        tot["vox"] += float(ce) * nb
        tot["kl"] += float(kl) * nb
        tot["prof"] += float(model.profile_loss(fr, t)) * nb
        tot["ae_kl"] += float(kla) * nb
        tot["ae_prof"] += float(model.profile_loss(fa, t)) * nb
        tot["zerr"] += float(((zs.mean(0) - zv) ** 2).mean(1).sum())
        tot["Ferr"] += float(((model.F(zv) - model.standardize(s).flatten(1)) ** 2).mean(1).sum())
        p = torch.sigmoid(model.preg(s_n))
        tot["perr"] += float(((p - model._pn(b)) ** 2).mean(1).sum())
        mn += torch.minimum(fr, t).sum((0, 1, 2, 3))
        mx += torch.maximum(fr, t).sum((0, 1, 2, 3))
        n += nb
    res = {k: v / max(n, 1) for k, v in tot.items()}
    for k in ("zerr", "Ferr", "perr"):
        res[k] = math.sqrt(res[k])
    res["param_rmse_norm"] = res.pop("perr")
    iou = (mn / mx.clamp_min(1e-12)).cpu().numpy()
    res["iou"] = {m: float(x) for m, x in zip(model.MATERIALS_, iou)}
    res["iou"]["mean"] = float(iou.mean())
    res["score"] = res["kl"] + cfg.w_prof * res["prof"]
    return res


@torch.no_grad()
def predict_quadrants(model, S_dev: torch.Tensor, idx, noise, noise_seed: int, cfg, dev, refine=False, bs=128):
    """Noisy spectra of idx (fixed noise seed) -> dict(q ensemble-mean quadrants (n,NZ,QY,QX,5),
    params_hat (n,n_params) [, chi2_before, chi2_after])."""
    gen = torch.Generator().manual_seed(noise_seed)
    K = model.K
    outs, c0s, c1s, phat = [], [], [], []
    for i in range(0, len(idx), bs):
        b = torch.as_tensor(idx[i:i + bs], device=dev)
        s_n = model.standardize(noise(b, S_dev[b], gen))
        z = model.encode_spectra(s_n)
        if refine:
            z, c0, c1 = model.refine_latent(s_n.flatten(1), z)
            c0s.append(c0.mean(0).cpu())
            c1s.append(c1.mean(0).cpu())
        fr = model.decode(z.reshape(K * len(b), -1))
        fr = fr.reshape(K, len(b), *fr.shape[1:]).mean(0)
        outs.append(fr.cpu())
        p = torch.sigmoid(model.preg(s_n))
        phat.append((model.plo + p * (model.phi - model.plo)).cpu())
    res = dict(q=torch.cat(outs).numpy(), params_hat=torch.cat(phat).numpy().astype(np.float64))
    if refine:
        res["chi2_before"] = torch.cat(c0s).numpy()
        res["chi2_after"] = torch.cat(c1s).numpy()
    return res


def train_all(db: str = "data/gaa/db.npz", vox: str = "data/gaa/voxels.npy", out: str = "models/gaa/",
              epochs: int | None = None, device: str = "auto", time_budget: float | None = None,
              log_path: str | None = "results/gaa/train_log.json", max_n: int | None = None,
              verbose: bool = True, progress=None, final_eval: bool = True, model_cls=None, **overrides):
    """Staged training (one time budget, split by ``cfg.stage_frac``; unused time rolls over):

      A "ae"  : voxel auto-encoder (Ev, D: CE + w_prof*profile loss, latent noise) + surrogate F(zv)
                + 15-parameter baseline P (spectrum -> params).  Fixes the reconstruction floor.
      B "enc" : Ev, D frozen; latents zv of all samples precomputed; K spectrum encoders regress zv from
                noisy spectra (whitened latent MSE), F refined on the frozen latents.  ~9 ms/step.
      C "e2e" : encoders fine-tuned end-to-end through the frozen decoder (CE + w_prof*profile loss on
                the decoded voxels of a random head per sample + w_match * latent MSE) + aleatoric head.

    Every stage keeps its best epoch on val (A: AE KL + w_prof*prof, B: latent error, C: e2e KL +
    w_prof*prof; P: val param RMSE).  Then val calibration (sig_z, sig_F, aleatoric scale, SiGe
    threshold), save, and the final logic-metric evaluation on val/test (voxel floor, AE floor, direct,
    refined, parameter baseline).  Normalisation statistics: train split only.
    ``epochs`` = max epochs of stage A (B, C: cfg.epochs_enc, cfg.epochs_e2e).
    progress(frac_total, note) is called after every epoch.  Returns (model, log).
    model_cls: GAAModel subclass with the structure hooks (default GAAModel; e.g. dram_ml.DRAMModel)."""
    model_cls = model_cls or GAAModel
    if epochs is not None:
        overrides["epochs"] = int(epochs)
    if time_budget is not None:
        overrides["time_budget_s"] = float(time_budget)
    cfg = model_cls.config_cls(**overrides)
    set_seed(cfg.seed)
    if cfg.torch_threads:
        torch.set_num_threads(int(cfg.torch_threads))   # shared machine: MPS does the work, keep CPU light
    dev = pick_device(device)
    T0 = time.time()
    data = model_cls.load_db(db, vox, max_n=max_n, verbose=verbose)
    t_load = time.time() - T0
    split = data["split"]
    itr, iva, ite = (np.where(split == k)[0] for k in (0, 1, 2))
    if len(itr) == 0 or len(iva) == 0:
        raise ValueError("need non-empty train and val splits")
    n_wl = data["spectra"].shape[-1]
    model = model_cls(cfg, n_wl).to(dev)
    Gs = model.geom
    noise = SpecNoise(data["spectra"], cfg.noise_level, dev)

    # normalisation statistics: TRAIN only
    Str = data["spectra"][itr].astype(np.float64)
    mu = Str.mean(0)
    sd = (Str - mu).std(axis=(0, 2))[:, None] + 1e-8
    model.mu.copy_(torch.tensor(mu, dtype=torch.float32))
    model.sd.copy_(torch.tensor(sd, dtype=torch.float32))
    S_dev = torch.as_tensor(data["spectra"]).to(dev)
    sub = torch.as_tensor(itr[:1024], device=dev)
    sig_n = torch.stack([noise(sub, S_dev[sub]) - S_dev[sub] for _ in range(8)]).pow(2).mean((0, 1)).sqrt()
    model.sig_noise.copy_((sig_n / model.sd).reshape(-1))
    Pn_dev = torch.tensor(np.clip((data["params"] - Gs.PARAM_LO) / (Gs.PARAM_HI - Gs.PARAM_LO), 0, 1),
                          dtype=torch.float32, device=dev)
    model._pn = lambda b: Pn_dev[b]  # noqa: E731  (used by _evaluate)
    VQ = torch.from_numpy(data["vq"]).to(dev)   # uint8 quadrants on the device (61 kB/sample)
    K = cfg.n_heads
    spe = max(1, len(itr) // cfg.batch)
    g = torch.Generator().manual_seed(cfg.seed)
    log = dict(config=asdict(cfg), device=str(dev), n_train=int(len(itr)), n_val=int(len(iva)), n_test=int(len(ite)),
               noise_model=noise.kind, max_mirror_asymmetry=data["max_asym"], t_load_s=t_load,
               vq_bytes=int(data["vq"].nbytes), stages={}, epochs=[], monitor=[])
    val_seed = 12345
    mon_idx = iva[:64]
    mon_true = model.true_metrics_batch(data["params"][mon_idx]) if cfg.monitor_every else None
    budget = float(cfg.time_budget_s or 0.0)
    T_train = time.time()
    fr_cum = np.cumsum((0.0,) + tuple(cfg.stage_frac))

    def monitor(kind):
        if kind == "ae":
            with torch.no_grad():
                q = _decode_quadrants(model, model.ev(u8_to_frac(VQ[torch.as_tensor(mon_idx, device=dev)]))).cpu().numpy()
        else:
            q = model.clean(predict_quadrants(model, S_dev, mon_idx, noise, val_seed, cfg, dev)["q"])
        er = model.metric_errors(model.metrics_from_quadrants(q, official=False), mon_true, names=list(model.REPORT_METRICS))
        mm = {k: v.get("rmse") for k, v in er["metrics"].items()}
        mm["ok_rate"] = er["ok_rate_pred"]
        return mm

    def run_stage(si, name, E_max, params, lr, step_fn, eval_fn, snap_modules, mon_kind=None, eval_every=1, frozen=()):
        """Generic epoch loop with its own optimiser, cosine schedule, time budget and best-epoch snapshot."""
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.wd)
        t_start = time.time()
        if budget > 0:
            used = t_start - T_train
            left_frac = (fr_cum[-1] - fr_cum[si]) or 1.0
            stage_budget = max(0.0, budget - used) * cfg.stage_frac[si] / left_frac
        else:
            stage_budget = 0.0
        E = int(E_max)
        total = E * spe
        best = (float("inf"), None, -1)
        step = 0
        ep = 0
        hist = []
        while ep < E:
            model.train()
            for m in frozen:
                m.eval()
            te = time.time()
            perm = itr[torch.randperm(len(itr), generator=g).numpy()]
            acc = None
            for bi in range(spe):
                b = torch.as_tensor(perm[bi * cfg.batch:(bi + 1) * cfg.batch], device=dev)
                for gp in opt.param_groups:
                    gp["lr"] = _lr_at(step, total, lr, cfg.warmup_frac)
                loss, parts = step_fn(b)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                step += 1
                v = torch.stack([loss.detach()] + [p.detach() for p in parts.values()])
                acc = v if acc is None else acc + v
            tr = dict(zip(["loss"] + list(parts.keys()), (acc / spe).cpu().tolist()))
            t_ep = time.time() - te
            rec = dict(stage=name, epoch=ep, train=tr, t_epoch_s=t_ep, lr=opt.param_groups[0]["lr"])
            if ep % eval_every == eval_every - 1 or ep == E - 1:
                tv = time.time()
                va = eval_fn()
                rec["val"] = va
                rec["t_val_s"] = time.time() - tv
                if va["score"] < best[0]:
                    best = (va["score"], [copy.deepcopy({k: x.detach().clone() for k, x in m.state_dict().items()})
                                          for m in snap_modules], ep)
                if mon_kind and cfg.monitor_every and (ep % cfg.monitor_every == cfg.monitor_every - 1 or ep == E - 1):
                    rec["monitor"] = monitor(mon_kind)
                    log["monitor"].append(dict(stage=name, epoch=ep, **rec["monitor"]))
            rec["elapsed_s"] = time.time() - T_train
            log["epochs"].append(rec)
            hist.append(rec)
            if verbose and ("val" in rec):
                va = rec["val"]
                msg = (f"[{name}] ep {ep:3d}/{E} " + " ".join(f"{k} {v:.4f}" for k, v in tr.items())
                       + " | val " + " ".join(f"{k} {va[k]:.4f}" for k in va.get("_show", [])) + f" [{t_ep:.2f}s]")
                if "monitor" in rec:
                    mm = rec["monitor"]
                    msg += ("\n      monitor(64 val, rmse nm) " + " ".join(
                        f"{k} {mm[k]:.3f}" for k in model.MONITOR_KEYS if mm.get(k) is not None) + f" ok {mm['ok_rate']:.2f}")
                print(msg, flush=True)
            ep += 1
            if progress is not None:
                try:
                    f_stage = ep / E
                    progress(fr_cum[si] + (fr_cum[si + 1] - fr_cum[si]) * f_stage,
                             f"{name} epoch {ep}/{E}" + (f", val {rec['val']['score']:.4f}" if "val" in rec else ""))
                except Exception as ex:  # progress display must never kill training
                    print(f"[progress] {ex}")
            if ep >= 2 and stage_budget > 0:   # re-estimated every epoch (val/monitor cost included)
                per = (time.time() - t_start) / ep
                max_ep = max(ep + 1, 3, int(stage_budget / per))
                if max_ep < E:
                    if verbose and "budget_cut" not in log["stages"].get(name, {}):
                        print(f"[budget:{name}] {per:.2f}s/epoch, stage budget {stage_budget:.0f}s -> epochs {E} -> {max_ep}",
                              flush=True)
                        log["stages"].setdefault(name, {})["budget_cut"] = True
                    E = max_ep
                    total = E * spe
        for m, sd_ in zip(snap_modules, best[1]):
            m.load_state_dict(sd_)
        log["stages"][name] = dict(log["stages"].get(name, {}), epochs_run=ep, best_epoch=best[2], best_score=best[0], t_s=time.time() - t_start,
                                   s_per_epoch=(time.time() - t_start) / max(ep, 1))
        if verbose:
            print(f"[{name}] done: {ep} epochs in {time.time() - t_start:.0f}s, best epoch {best[2]} (score {best[0]:.4f})",
                  flush=True)
        return best

    # ---------------- stage A: auto-encoder + surrogate + parameter baseline
    best_p = [float("inf"), None, -1]

    def step_A(b):
        t = u8_to_frac(VQ[b])
        s = S_dev[b]
        zv = model.ev(t)
        zvn = zv + cfg.z_noise * torch.randn_like(zv)
        lg = model.dec(zvn)
        l_ce, _ = soft_ce(lg, t)
        l_pr = model.profile_loss(lg.softmax(-1), t)
        l_F = ((model.F(zvn) - model.standardize(s).flatten(1)) ** 2).mean()
        l_p = ((torch.sigmoid(model.preg(model.standardize(noise(b, s)))) - Pn_dev[b]) ** 2).mean()
        l_zs = ((model.zhead(zv) - (2.0 * Pn_dev[b] - 1.0)) ** 2).mean()
        loss = (l_ce + cfg.w_prof * l_pr + cfg.w_F * l_F + cfg.w_param * l_p + cfg.w_zsup * l_zs
                + cfg.z_l2 * (zv ** 2).mean())
        return loss, dict(ce=l_ce, prof=l_pr, F=l_F, param=l_p, zsup=l_zs)

    def eval_A():
        va = _evaluate_ae(model, S_dev, VQ, iva, noise, val_seed, cfg, dev)
        if va["param_rmse_norm"] < best_p[0]:
            best_p[:] = [va["param_rmse_norm"], {k: v.detach().clone() for k, v in model.preg.state_dict().items()}, len(log["epochs"])]
        va["score"] = va["ae_kl"] + cfg.w_prof * va["ae_prof"]
        va["_show"] = ["ae_kl", "ae_prof", "Ferr", "param_rmse_norm"]
        return va

    pA = [p for m in (model.ev, model.dec.fc, model.dec.zup, model.dec.sl, model.F, model.preg, model.zhead)
          for p in m.parameters()]
    pA += [model.dec.pos] + [p for n_, p in model.dec.named_parameters() if n_.startswith("head")]
    run_stage(0, "ae", cfg.epochs, pA, cfg.lr, step_A, eval_A, [model.ev, model.dec, model.F, model.zhead], mon_kind="ae")
    model.preg.load_state_dict(best_p[1])
    log["best_epoch_param_baseline"] = best_p[2]

    # ---------------- stage B: spectrum encoders -> frozen latents
    for p in list(model.ev.parameters()) + list(model.dec.parameters()):
        p.requires_grad_(False)
    model.ev.eval()
    model.dec.eval()
    with torch.no_grad():
        Zt = torch.zeros(len(split), cfg.zdim, device=dev)
        for i in range(0, len(split), 256):
            b = torch.arange(i, min(i + 256, len(split)), device=dev)
            Zt[b] = model.ev(u8_to_frac(VQ[b]))
        zsd = Zt[torch.as_tensor(itr, device=dev)].std(0).clamp_min(1e-4)   # whitening (train only)

    def step_B(b):
        zs = model.encode_spectra(model.standardize(noise(b, S_dev[b])))
        l_m = (((zs - Zt[b]) / zsd) ** 2).mean()
        zn = Zt[b] + cfg.z_noise * torch.randn_like(Zt[b])
        l_F = ((model.F(zn) - model.standardize(S_dev[b]).flatten(1)) ** 2).mean()
        return l_m + cfg.w_F * l_F, dict(match=l_m, F=l_F)

    def eval_B():
        gen = torch.Generator().manual_seed(val_seed)
        with torch.no_grad():
            bi = torch.as_tensor(iva, device=dev)
            zs = model.encode_spectra(model.standardize(noise(bi, S_dev[bi], gen)))
            zerr = float((((zs.mean(0) - Zt[bi]) / zsd) ** 2).mean().sqrt())
            Ferr = float(((model.F(Zt[bi]) - model.standardize(S_dev[bi]).flatten(1)) ** 2).mean().sqrt())
        return dict(score=zerr, zerr_white=zerr, Ferr=Ferr, _show=["zerr_white", "Ferr"])

    pB = list(model.enc.parameters()) + list(model.F.parameters())
    run_stage(1, "enc", cfg.epochs_enc, pB, cfg.lr, step_B, eval_B, [model.enc, model.F], eval_every=5,
              frozen=(model.ev, model.dec))

    # ---------------- stage C: end-to-end through the frozen decoder (+ aleatoric head)
    for p in model.dec.ale.parameters():
        p.requires_grad_(True)

    def step_C(b):
        t = u8_to_frac(VQ[b])
        zs = model.encode_spectra(model.standardize(noise(b, S_dev[b])))
        l_m = (((zs - Zt[b]) / zsd) ** 2).mean()
        B = t.shape[0]
        kidx = torch.randint(0, K, (B,), device=dev)
        lg, lv = model.dec(zs[kidx, torch.arange(B, device=dev)], with_logvar=True)
        l_ce, _ = soft_ce(lg, t)
        pv = lg.softmax(-1)
        l_pr = model.profile_loss(pv, t)
        l_ale = 0.5 * (((pv.detach() - t) ** 2) * torch.exp(-lv) + lv).mean()
        loss = l_ce + cfg.w_prof * l_pr + cfg.w_match * l_m + cfg.w_ale * l_ale
        return loss, dict(ce=l_ce, prof=l_pr, match=l_m, ale=l_ale)

    def eval_C():
        va = _evaluate(model, S_dev, VQ, iva, noise, val_seed, cfg, dev)
        va["_show"] = ["kl", "prof", "ae_kl", "zerr", "iou_mean"]
        va["iou_mean"] = va["iou"]["mean"]
        return va

    pC = list(model.enc.parameters()) + list(model.dec.ale.parameters())
    run_stage(2, "e2e", cfg.epochs_e2e, pC, cfg.lr * cfg.lr_e2e_mult, step_C, eval_C, [model.enc, model.dec.ale],
              mon_kind="e2e", frozen=(model.ev, model.dec))
    for p in model.parameters():
        p.requires_grad_(True)
    log["t_train_s"] = time.time() - T_train

    calibrate(model, S_dev, VQ, iva, noise, cfg, dev, log, data["params"])
    model.meta = dict(trained=time.strftime("%Y-%m-%d %H:%M:%S"), db=os.path.abspath(db), stages=log["stages"],
                      n_train=int(len(itr)), noise_model=log["noise_model"], sige_min=model.sige_min)
    if out:
        model.save(out)   # save before the (slower) final evaluation
    if final_eval:
        tf = time.time()
        log["final"] = final_evaluation(model, data, S_dev, VQ, iva, ite, noise, cfg, dev, verbose=verbose)
        log["t_final_eval_s"] = time.time() - tf
    log["t_total_s"] = time.time() - T0
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w") as f:
            json.dump(_jsonable(log), f, indent=1)
    if verbose:
        print(f"[done] total {log['t_total_s']:.1f}s (train {log['t_train_s']:.1f}s)", flush=True)
    return model, log


@torch.no_grad()
def _evaluate_ae(model, S_dev, VQ, idx, noise, seed, cfg, dev, bs=128):
    """Stage-A validation: AE KL / profile MSE, surrogate error, baseline param error."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    tot = dict(ae_kl=0.0, ae_prof=0.0, Ferr=0.0, perr=0.0)
    n = 0
    for i in range(0, len(idx), bs):
        b = torch.as_tensor(idx[i:i + bs], device=dev)
        t = u8_to_frac(VQ[b])
        s = S_dev[b]
        zv = model.ev(t)
        fa = model.decode(zv)
        _, kl = soft_ce(torch.log(fa.clamp_min(1e-10)), t)
        nb = len(b)
        tot["ae_kl"] += float(kl) * nb
        tot["ae_prof"] += float(model.profile_loss(fa, t)) * nb
        tot["Ferr"] += float(((model.F(zv) - model.standardize(s).flatten(1)) ** 2).mean(1).sum())
        p = torch.sigmoid(model.preg(model.standardize(noise(b, s, gen))))
        tot["perr"] += float(((p - model._pn(b)) ** 2).mean(1).sum())
        n += nb
    res = {k: v / max(n, 1) for k, v in tot.items()}
    res["Ferr"] = math.sqrt(res["Ferr"])
    res["param_rmse_norm"] = math.sqrt(res.pop("perr"))
    return res


@torch.no_grad()
def calibrate(model, S_dev, VQ, iva, noise, cfg, dev, log, params):
    """Validation-split calibration: sig_z (encoder latent error), sig_F (surrogate error), aleatoric
    variance scale, and the post-processing tuning ``model.tune_post`` (GAA: SiGe clean threshold,
    ``tune_sige``) on the first 300 val samples."""
    model.eval()
    K = model.K
    gen = torch.Generator().manual_seed(999)
    zerr, Fe = [], []
    e2 = ve = va_ = 0.0
    model.ale_scale.fill_(1.0)
    qs = []
    for i in range(0, len(iva), 128):
        b = torch.as_tensor(iva[i:i + 128], device=dev)
        t = u8_to_frac(VQ[b])
        s = S_dev[b]
        zv = model.ev(t)
        zs = model.encode_spectra(model.standardize(noise(b, s, gen)))
        zerr.append(zs - zv[None])
        Fe.append(model.F(zv) - model.standardize(s).flatten(1))
        fr, av = model.decode(zs.reshape(K * len(b), -1), with_logvar=True)
        fr = fr.reshape(K, len(b), *fr.shape[1:])
        av = av.reshape(K, len(b), *av.shape[1:])
        m = fr.mean(0)
        e2 += float(((m - t) ** 2).sum())
        ve += float(fr.var(0, unbiased=False).sum())
        va_ += float(av.mean(0).sum())
        qs.append(m.cpu())
    model.sig_z.copy_(torch.cat(zerr, 1).pow(2).mean((0, 1)).sqrt().clamp_min(1e-3))
    model.sig_F.copy_(torch.cat(Fe).pow(2).mean(0).sqrt())
    model.ale_scale.fill_(max(e2 - ve, 0.0) / max(va_, 1e-12))
    # SiGe threshold on val (res_w metric; fast recipe = same numbers as official)
    q = torch.cat(qs).numpy()
    nsel = min(len(iva), 300)
    log["calibration"] = dict(sig_z=model.sig_z.cpu().tolist(), sig_F_mean=float(model.sig_F.mean()),
                              sig_noise_mean=float(model.sig_noise.mean()), ale_scale=float(model.ale_scale),
                              sige_tuning=model.tune_post(q[:nsel], params[iva[:nsel]]))


def tune_sige(model, q, P, grid=(0.0, 0.02, 0.05, 0.1, 0.2, 0.3)) -> dict:
    """Choose the SiGe clean threshold minimising the RMS res_w error (val)."""
    tm = true_metrics_batch(P)
    res = {}
    for th in grid:
        er = metric_errors(metrics_from_quadrants(clean_frac(q, th), official=False), tm, names=["res_w"])
        res[th] = er["metrics"]["res_w"].get("rmse", float("inf"))
    best = min(res, key=lambda k: res[k])
    model.sige_min = float(best)
    return dict(grid={str(k): v for k, v in res.items()}, chosen=float(best))


def final_evaluation(model, data, S_dev, VQ, iva, ite, noise, cfg, dev, verbose=True) -> dict:
    """Logic-metric errors on val/test subsets, scored against TWO labelled references:
      r[mode]          vs ref "fine"  = true_metrics(params) (analytic 0.05 nm profile)
      r["vs_voxel"][mode] vs ref "voxel" = logic_metrics(extract_profile(true voxels)) -- SPEC G1 primary
                       criterion (same voxel->profile function on both sides).  The two references differ
                       by r["vox_floor"] (grid + uint8), <= ~0.02 nm except Lg_top5/foot5 ~0.06 nm.
    modes:
      ae_floor   true voxels (uint8) -> AE -> extract_profile -> logic_metrics  (reconstruction floor)
      vox_floor  true voxels (uint8) -> extract_profile (only vs "fine": grid + uint8 floor)
      direct     noisy spectrum -> ensemble -> clean -> extract_profile
      refined    same with surrogate latent refinement
      baseline   noisy spectrum -> 15 params -> project -> gaa_voxel.voxelize -> extract_profile
    """
    fin = {}
    mfq = model.metrics_from_quadrants
    merr = model.metric_errors
    rep_m = list(model.REPORT_METRICS)
    for name, idx in (("val", iva), ("test", ite)):
        if len(idx) == 0:
            continue
        idx = idx[:cfg.eval_n]
        P = data["params"][idx]
        tm = model.true_metrics_batch(P)
        r = {"references": {"fine": "true_metrics(params), analytic 0.05 nm profile",
                            "voxel": "logic_metrics(gaa_voxel.extract_profile(true uint8 voxels)) (SPEC G1)"},
             "vs_voxel": {}}
        with torch.no_grad():
            t = torch.cat([u8_to_frac(VQ[torch.as_tensor(idx[i:i + 128], device=dev)]) for i in range(0, len(idx), 128)])
            aq = _decode_quadrants(model, torch.cat([model.ev(t[i:i + 128]) for i in range(0, len(t), 128)])).cpu().numpy()
            tq = t.cpu().numpy()
        vm = model.metrics_from_quadrants(tq)
        r["vox_floor"] = merr(vm, tm)

        def score(mode, pred):
            r[mode] = merr(pred, tm)
            r["vs_voxel"][mode] = merr(pred, vm)

        score("ae_floor", mfq(aq))
        d = predict_quadrants(model, S_dev, idx, noise, 777, cfg, dev)
        score("direct", mfq(model.clean(d["q"])))
        r["direct_iou"] = _iou_np(d["q"], tq, model.MATERIALS_)
        d2 = predict_quadrants(model, S_dev, idx, noise, 777, cfg, dev, refine=True)
        score("refined", mfq(model.clean(d2["q"])))
        r["refined_chi2_surrogate"] = dict(before=float(np.median(d2["chi2_before"])), after=float(np.median(d2["chi2_after"])))
        ph = d["params_hat"]
        r["baseline_param_rmse"] = {n: float(np.sqrt(np.mean((ph[:, j] - P[:, j]) ** 2)))
                                    for j, n in enumerate(model.geom.PARAM_NAMES)}
        pp = np.stack([model.project_params(p) for p in ph])
        fv = model.voxelize_batch(pp)
        if fv is not None:
            fq = np.asarray(fv)[..., :tq.shape[-3], :tq.shape[-2], :]
            score("baseline", mfq(fq))
            r["baseline_iou"] = _iou_np(fq, tq, model.MATERIALS_)
        fin[name] = r
        if verbose:
            for mode in ("vox_floor", "ae_floor", "direct", "refined", "baseline"):
                if mode in r:
                    print(f"[{name}/{mode} vs fine true_metrics]\n" + format_metric_table(r[mode], rep_m), flush=True)
            for mode, e in r["vs_voxel"].items():
                print(f"[{name}/{mode} vs voxel truth (SPEC G1)]\n" + format_metric_table(e, rep_m), flush=True)
    return fin


def _iou_np(qp, qt, materials=MATERIALS) -> dict:
    qp, qt = np.asarray(qp, np.float64), np.asarray(qt, np.float64)
    red = tuple(range(qp.ndim - 1))
    mn = np.minimum(qp, qt).sum(red)
    mx = np.maximum(qp, qt).sum(red)
    iou = np.where(mx > 0, mn / np.maximum(mx, 1e-12), 1.0)
    d = {m: float(x) for m, x in zip(materials, iou)}
    d["mean"] = float(iou.mean())
    return d
