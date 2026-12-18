"""DRAM BCAT WL-trench Voxel-OCD ML: spectrum (5, W) -> material voxel fractions (50, 32, 32, 4).

Owner: ocd-ml-expert.  Design: reports/dram_ml_expert.md (SPEC v3.0 D1-D2).

Re-uses the GAA model family of ``ocdvox.gaa_ml`` (generalised there with grid / structure hooks, GAA
behaviour unchanged): voxel auto-encoder with latent anchoring, K-head spectrum-encoder ensemble,
forward surrogate F(z) with MAP latent refinement, spectrum -> 13-parameter regression baseline,
quadrant prediction + exact x/y mirror, the 3-stage time-budgeted trainer (``gaa_ml.train_all``),
validation calibration and the final evaluation.  This module only supplies the DRAM structure:

  * grid NZ=50 (z = 50 .. -200 nm, DZ = 5), quadrant (16, 16) of the 32x32 cell, 4 materials
    (air, Si, SiO2, Si3N4); quadrant ix = 15 touches the WL-trench centre line (x = PX/2),
    iy = 15 the AA centre line (y = PY/2), iy = 0 the STI centre row, ix = 0 the x-edge column;
  * the differentiable DRAM profile ``profile_torch`` = the voxel recipe of reports/dram_expert.md
    sect. 4.1 written in torch on the quadrant (linear in the fractions: no clip, no division);
  * the DRAM profile loss (``DRAMModel.profile_loss``) = per-slice profile MSE [nm^2]
    + (w_int / w_prof) x depth-integral loss: squared errors [nm^2] of the z-integrals that ARE the
    depth metrics of dram_geometry.dram_metrics (z_top, Si top z0, t_hm, t_pad, d_si = int(si_e - si_c),
    d_sti = int(si_e - ox_c), h_fin = int(si_c - ox_c)) and of three area-mean widths (Si-trench mean CD,
    STI-trench mean CD, fin mean width).  Per-slice losses see a 5 nm interface shift as two
    partial-slice errors; the integral loss sees it as one nm-scale error -> depth weighting;
  * DRAM metrics / control limits / true_metrics from ``ocdvox.dram_geometry``; official profile
    extraction from ``ocdvox.dram_voxel.extract_profile`` (numpy quadrant recipe as fallback, equal).

The surrogate residual is NOT a success criterion: closure is judged with RCWA (dram_spectra).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as Fn

from ocdvox import dram_geometry as G
from ocdvox import gaa_ml as GM
from ocdvox.gaa_ml import (Config, GAAModel, VoxDecoder, VoxEncoder, quadrant_to_full, soft_ce,  # noqa: F401
                           symmetrize, u8_to_frac)

# --------------------------------------------------------------------------- constants
MATERIALS = G.MATERIALS
NMAT = len(MATERIALS)
AIR, SI, SIO2, SIN = 0, 1, 2, 3
NZ, NY, NX = G.NZ, G.NY, G.NX
QY, QX = NY // 2, NX // 2
DZ, DXV, DYV = G.DZ, G.DXV, G.DYV
N_PARAMS = G.N_PARAMS
PARAM_NAMES = G.PARAM_NAMES
GRID = dict(nz=NZ, qy=QY, qx=QX, nmat=NMAT)
PROF_KEYS = ("a_u",) + tuple(G.PROFILE_KEYS)                         # 12 per-slice profile keys
FRAC_KEYS = ("a_u", "si_c", "ox_c", "sn_e", "ox_e", "si_e")           # window fractions (x DZ -> nm)
WIDTH_KEYS = ("si_a", "ox_a", "sn_a", "ox_s", "w_c", "w_e")           # widths [nm]
INT_KEYS = ("z_top", "z0", "t_hm", "t_pad", "d_si", "d_sti", "h_fin", "cd_tr", "cd_st", "w_fin")
METRICS_ALL = tuple(G.METRIC_NAMES)
LIMITS_L0 = dict(G.CONTROL_LIMITS_L0)
LIMITS_L1 = dict(getattr(G, "CONTROL_LIMITS_L1", LIMITS_L0))
REPORT_METRICS = tuple(dict.fromkeys(tuple(G.KEY_METRICS) + tuple(METRICS_ALL)))
MONITOR_KEYS = ("d_si", "d_sti", "h_fin", "w_fin", "cd_m", "cd_b", "swa", "t_hm", "w_aa")
MODEL_DIR = "models/dram/"

_VOXELIZER = None   # optional override (module with voxelize_batch / extract_profile), for tests


def set_voxelizer(mod) -> None:
    """Use ``mod`` (voxelize_batch, extract_profile) instead of ocdvox.dram_voxel (smoke tests before the
    official module exists).  ``None`` restores the default."""
    global _VOXELIZER
    _VOXELIZER = mod


def _dv():
    if _VOXELIZER is not None:
        return _VOXELIZER
    try:
        from ocdvox import dram_voxel
        return dram_voxel
    except Exception:  # pragma: no cover - dram_voxel not written yet
        return None


def full_to_quadrant(frac):
    """(..., NZ, NY, NX, M) -> corner quadrant (..., NZ, QY, QX, M) (no symmetrisation)."""
    return frac[..., :QY, :QX, :]


# --------------------------------------------------------------------------- profile (differentiable)
def profile_torch(q: torch.Tensor) -> dict:
    """DRAM profile (reports/dram_expert.md 4.1) from quadrant fractions q (B, NZ, QY, QX, 4) -> {key: (B, NZ)}.

    Windows (full grid -> quadrant by mirror symmetry): AA centre rows iy {15,16} -> iy = QY-1; STI centre
    rows {0,31} -> iy = 0; trench-centre columns {15,16} -> ix = QX-1; x-edge columns {0,31} -> ix = 0.
    Widths are full-cell sums (2 x quadrant sum) x voxel size.  Linear in q."""
    rc = q[:, :, QY - 1]                    # (B,NZ,QX,M) AA-centre row
    rs = q[:, :, 0]                         # STI-centre row
    cc = q[:, :, :, QX - 1]                 # (B,NZ,QY,M) trench-centre column
    ce = q[:, :, :, 0]                      # x-edge column
    e = q[:, :, QY - 1, 0]                  # (B,NZ,M) x-edge x AA-centre block
    return dict(
        a_u=e[..., AIR],
        si_a=2.0 * DXV * rc[..., SI].sum(-1), ox_a=2.0 * DXV * rc[..., SIO2].sum(-1),
        sn_a=2.0 * DXV * rc[..., SIN].sum(-1), ox_s=2.0 * DXV * rs[..., SIO2].sum(-1),
        si_c=q[:, :, QY - 1, QX - 1, SI], ox_c=q[:, :, 0, QX - 1, SIO2],
        w_c=2.0 * DYV * cc[..., SI].sum(-1), w_e=2.0 * DYV * ce[..., SI].sum(-1),
        sn_e=e[..., SIN], ox_e=e[..., SIO2], si_e=e[..., SI],
    )


def integrals_torch(pr: dict) -> dict:
    """Depth integrals [nm] of a profile dict (B, NZ) -> {INT_KEYS: (B,)}.  The first seven are exactly the
    dram_metrics definitions (z_top, z0, t_hm, t_pad, d_si, d_sti, h_fin; clip-free: fractions are in
    [0,1]); cd_tr / cd_st / w_fin are area means (Si-trench area / d_si, STI-trench area / d_sti,
    fin area / h_fin) - smooth surrogates of the windowed CD metrics."""
    S = lambda a: DZ * a.sum(-1)  # noqa: E731
    si_e, si_c, ox_c = S(pr["si_e"]), S(pr["si_c"]), S(pr["ox_c"])
    d_si, d_sti = si_e - si_c, si_e - ox_c
    h_fin = si_c - ox_c
    a_tr = S(G.PX * pr["si_e"] - pr["si_a"])                          # AA-row trench area below z0
    a_st = S(G.PX * pr["si_e"] - (pr["ox_s"] - pr["ox_a"]))           # STI-row trench area below z0
    a_fin = S(pr["w_c"] * (1.0 - pr["ox_c"]))                         # fin area (trench-centre column)
    return dict(z_top=G.Z_TOP - S(pr["a_u"]), z0=G.Z_BOT + si_e, t_hm=S(pr["sn_e"]), t_pad=S(pr["ox_e"]),
                d_si=d_si, d_sti=d_sti, h_fin=h_fin, cd_tr=a_tr / d_si.clamp_min(1.0),
                cd_st=a_st / d_sti.clamp_min(1.0), w_fin=a_fin / h_fin.clamp_min(1.0))


def slice_profile_loss(pp: dict, pt: dict) -> torch.Tensor:
    """Per-slice profile MSE [nm^2] averaged over the 12 keys (fractions x DZ -> nm, widths in nm)."""
    tot = 0.0
    for k in FRAC_KEYS:
        tot = tot + ((DZ * (pp[k] - pt[k])) ** 2).mean()
    for k in WIDTH_KEYS:
        tot = tot + ((pp[k] - pt[k]) ** 2).mean()
    return tot / len(PROF_KEYS)


INT_DELTA = 2.0   # [nm] Huber transition of the integral loss


def integral_loss(pp: dict, pt: dict, delta: float = INT_DELTA) -> torch.Tensor:
    """Depth-integral loss [nm^2]: mean over INT_KEYS of 2 x Huber(err, delta) (= err^2 for |err| <= delta,
    linear beyond: an untrained decoder has z0 / d_si errors of ~100 nm whose squared gradient would swamp
    the voxel CE under gradient clipping).  Ratios use the predicted denominators clamped at 1 nm."""
    ip, it = integrals_torch(pp), integrals_torch(pt)
    return sum(2.0 * Fn.huber_loss(ip[k], it[k], delta=delta) for k in INT_KEYS) / len(INT_KEYS)


def profile_loss(qp: torch.Tensor, qt: torch.Tensor, int_ratio: float = 0.0):
    """slice_profile_loss + int_ratio * integral_loss (both nm^2)."""
    pp, pt = profile_torch(qp), profile_torch(qt)
    out = slice_profile_loss(pp, pt)
    if int_ratio:
        out = out + int_ratio * integral_loss(pp, pt)
    return out


def extract_profile_quadrant(q: np.ndarray) -> list[dict]:
    """Numpy batch version of the official recipe on quadrants (n, NZ, QY, QX, 4) -> list of profile dicts
    (z_edges, z, a_u, PROFILE_KEYS, valid, top_z, cd_a, cd_s) as dram_voxel.extract_profile.  Fast
    monitoring; the final evaluation uses dram_voxel.extract_profile on the mirrored full grid."""
    q = np.asarray(q, np.float64)
    if q.ndim == 4:
        q = q[None]
    with torch.no_grad():
        pt = {k: v.numpy() for k, v in profile_torch(torch.from_numpy(q)).items()}
    e = G.z_edges()
    dz = e[:-1] - e[1:]
    out = []
    for i in range(q.shape[0]):
        d = dict(z_edges=e, z=0.5 * (e[:-1] + e[1:]))
        for k in PROF_KEYS:
            d[k] = pt[k][i]
        d["valid"] = d["a_u"] < 0.5
        d["top_z"] = float(e[0] - (d["a_u"] * dz).sum())
        d.update(G.display_profile(d))
        out.append(d)
    return out


# --------------------------------------------------------------------------- metrics
def metrics_from_quadrants(q: np.ndarray, official: bool = True) -> dict:
    """DRAM metrics of quadrant fracs (n, NZ, QY, QX, 4) -> {metric: (n,)} incl. 'ok'.
    official=True: dram_voxel.extract_profile on the mirrored full grid (SPEC D1); otherwise (or if
    dram_voxel is missing) the numpy quadrant recipe."""
    dv = _dv()
    q = np.asarray(q)
    if official and dv is not None and hasattr(dv, "extract_profile"):
        profs = [dv.extract_profile(quadrant_to_full(q[i]).astype(np.float32)) for i in range(q.shape[0])]
    else:
        profs = extract_profile_quadrant(q)
    return G.dram_metrics_batch(profs)


def true_metrics_batch(P: np.ndarray) -> dict:
    ms = [G.true_metrics(p) for p in np.asarray(P, np.float64)]
    keys = list(METRICS_ALL) + ["ok"]
    return {k: np.array([m.get(k, np.nan) for m in ms], dtype=np.float64) for k in keys}


def metric_errors(pred: dict, true: dict, names=None) -> dict:
    """gaa_ml.metric_errors with the DRAM metric set and L0 / L1 control limits."""
    return GM.metric_errors(pred, true, names or list(METRICS_ALL), limits0=LIMITS_L0, limits1=LIMITS_L1)


def format_metric_table(err: dict, names=None) -> str:
    return GM.format_metric_table(err, names)


def clean_frac(frac):
    """Clip to [0, 1] and renormalise (no material re-assignment for DRAM)."""
    return GM.clean_frac(frac, 0.0)


# --------------------------------------------------------------------------- params
def project_params(p: np.ndarray) -> np.ndarray:
    """Regressed parameters -> valid ones (baseline voxelisation): clip to [PARAM_LO, PARAM_HI], then, if a
    physical constraint is still violated, bisect toward NOMINAL."""
    p = np.clip(np.asarray(p, np.float64), G.PARAM_LO, G.PARAM_HI)
    if G.constraint_ok(p[None])[0]:
        return p
    nom = G.NOMINAL.astype(np.float64)
    lo, hi = 0.0, 1.0
    for _ in range(30):
        t = 0.5 * (lo + hi)
        if G.constraint_ok((nom + t * (p - nom))[None])[0]:
            lo = t
        else:
            hi = t
    return nom + lo * (p - nom)


# --------------------------------------------------------------------------- model
@dataclass
class DRAMConfig(Config):
    """gaa_ml.Config with DRAM defaults (see reports/dram_ml_expert.md 3)."""
    decoder: str = "band"           # row-prototype mixture; fake-DB AE test: faster/step and lower floor than "raster"
    dec_rank: int = 4               # row prototypes (AA row: air|Si, STI row: air|SiO2, HM row, pad row; z-interfaces mix)
    dec_strips: int = 3             # (raster only)
    dec_bands: int = 3              # (raster only)
    w_prof: float = 0.3
    w_int: float = 0.1              # depth-integral loss weight [1/nm^2] (0 = off)
    prof_scale: float = 10.0        # encoder input scaling of profile values
    sige_min: float = 0.0           # unused (no SiGe)
    time_budget_s: float = 1500.0


class DRAMModel(GAAModel):
    """GAAModel with the DRAM grid / materials / profile / metrics.  ``predict(spectra)`` returns
    frac (B,50,32,32,4), frac_std, params_hat (B,13), params_z, z, z_refined, chi2_before/after
    [, metrics, metrics_std] - see GAAModel.predict."""
    geom = G
    config_cls = DRAMConfig
    MODEL_FILE = "dram_ml.pt"
    STATS_FILE = "dram_ml_stats.json"
    DEFAULT_DIR = MODEL_DIR
    GRID = GRID
    MATERIALS_ = MATERIALS
    REPORT_METRICS = REPORT_METRICS
    MONITOR_KEYS = MONITOR_KEYS
    METRIC_NAMES = METRICS_ALL

    def _make_ev(self, c):
        return VoxEncoder(c.zdim, 64, c.hidden, grid=GRID, profile_fn=profile_torch, prof_keys=PROF_KEYS,
                          prof_scale=getattr(c, "prof_scale", 10.0), edge_col=True)

    def _make_dec(self, c):
        return VoxDecoder(c.zdim, c.code, c.hidden, mode=c.decoder, rank=c.dec_rank, strips=c.dec_strips,
                          bands=c.dec_bands, grid=GRID, px=G.PX, py=G.PY)

    # ---- structure hooks used by gaa_ml.train_all / predict / final_evaluation
    def profile_loss(self, qp, qt):
        c = self.cfg
        r = float(getattr(c, "w_int", 0.0)) / max(float(c.w_prof), 1e-12)
        return profile_loss(qp, qt, r)

    def clean(self, q):
        return clean_frac(q)

    def metrics_from_quadrants(self, q, official: bool = True):
        return metrics_from_quadrants(q, official)

    def true_metrics_batch(self, P):
        return true_metrics_batch(P)

    def metric_errors(self, pred, true, names=None):
        return metric_errors(pred, true, names)

    def tune_post(self, q, P):
        return dict(note="no post-processing threshold for DRAM")

    def project_params(self, p):
        return project_params(p)

    def voxelize_batch(self, P):
        dv = _dv()
        if dv is None or not hasattr(dv, "voxelize_batch"):
            return None
        return np.asarray(dv.voxelize_batch(P))

    @classmethod
    def load_db(cls, db, vox, max_n=None, verbose=True):
        return GM.load_db(db, vox, max_n=max_n, verbose=verbose, grid=GRID, n_params=N_PARAMS)

    @classmethod
    def load(cls, out_dir: str = MODEL_DIR, device: str = "cpu") -> "DRAMModel":
        return super().load(out_dir, device)

    def save(self, out_dir: str = MODEL_DIR):
        return super().save(out_dir)


_CACHE = {}


def predict(spectra, model_dir: str = MODEL_DIR, device: str = "cpu", **kw) -> dict:
    key = (os.path.abspath(model_dir), device)
    if key not in _CACHE:
        _CACHE[key] = DRAMModel.load(model_dir, device)
    return _CACHE[key].predict(spectra, **kw)


# --------------------------------------------------------------------------- training
def train_all(db: str = "data/dram/db.npz", vox: str = "data/dram/voxels.npy", out: str = MODEL_DIR,
              epochs: int | None = None, device: str = "auto", time_budget: float | None = None,
              log_path: str | None = "results/dram/train_log.json", **kw):
    """Staged training of the DRAM model with the shared trainer ``gaa_ml.train_all`` (stages A auto-encoder
    + surrogate + 13-parameter baseline, B spectrum encoders -> frozen latents, C end-to-end; best epoch
    on val per stage; normalisation / latent whitening on train only; calibration on val; final
    evaluation on val/test vs true_metrics and vs the voxel truth).  Returns (model, log)."""
    return GM.train_all(db=db, vox=vox, out=out, epochs=epochs, device=device, time_budget=time_budget,
                        log_path=log_path, model_cls=DRAMModel, **kw)


def ood_errors(model: DRAMModel, spectra: np.ndarray, P: np.ndarray, edge: float = 0.025, names=None,
               refine: bool = False) -> dict:
    """Out-of-distribution check: metric errors on samples with at least one parameter in the outer ``edge``
    fraction of its range ("edge") vs all others ("core").  The generator prior helps less at the range
    edges; a large edge/core gap marks the ML gain as an optimistic upper bound."""
    P = np.asarray(P, np.float64)
    u = (P - G.PARAM_LO) / (G.PARAM_HI - G.PARAM_LO)
    is_edge = ((u < edge) | (u > 1 - edge)).any(1)
    r = model.predict(spectra, refine=refine, return_quadrant=True)
    pm = metrics_from_quadrants(r["frac"])
    tm = true_metrics_batch(P)
    out = dict(edge=edge, n_edge=int(is_edge.sum()), n_core=int((~is_edge).sum()))
    for name, m in (("edge", is_edge), ("core", ~is_edge)):
        if m.any():
            out[name] = metric_errors({k: v[m] for k, v in pm.items()}, {k: v[m] for k, v in tm.items()}, names)
    return out
