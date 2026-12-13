"""Voxel-OCD machine learning: measured spectrum (5, W) -> material voxel fractions (NZ, NY, NX, 4).

Owner: ocd-ml-expert.  See reports/ml_expert.md for the design rationale.

Architecture (all trained jointly in one loop, ``train_all``):

    Ev  : voxel encoder      quadrant fractions (4, NZ, 16, 16) -> z (zdim)
    D   : voxel decoder      z -> material logits (4, NZ, 16, 16) (softmax over materials)
                              + detached aleatoric head  -> log-variance of the fraction error
    Es_k: spectrum encoders  standardized spectrum (5, W) -> z        (k = 1..K deep ensemble)
    F   : forward surrogate  z -> standardized spectrum (5*W)
    P   : baseline           spectrum -> 13 generation parameters in [0, 1] (classic regression)

Physics built in:
  * lateral translation invariance of 0th-order reflection -> the DB uses the canonical
    (centred) hole; the model only ever predicts the canonical position;
  * x and y mirror symmetry -> the network predicts one quadrant (NZ, 16, 16, 4) and the
    full cell is obtained by exact mirroring (``quadrant_to_full``);
  * sub-wavelength structure -> only low-order Fourier content is observable: unobservable
    detail is expressed through ``frac_std`` (ensemble spread + learned aleatoric error +
    optional instrument-noise test-time augmentation), not hallucinated.

Inference: ``predict(spectra, refine=True)`` -> dict(frac, frac_std, params_hat, z, z_refined, ...)
with latent refinement  z* = argmin 1/2||F(z) - S||^2_W + lam/2 ||z - z0||^2_{Sigma_z^-1}
(W = 1/(sigma_noise^2 + sigma_F^2), Sigma_z = validation latent error of Es): a MAP estimate
with the encoder output as prior.  The surrogate residual is NOT a success criterion --
closure must be checked with RCWA (ocdvox.spectra.simulate_spectrum).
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

# --------------------------------------------------------------------------- constants
MATERIALS = ("air", "Si", "SiO2", "Si3N4")
NZ, NY, NX, NMAT = 40, 32, 32, 4
QY, QX = NY // 2, NX // 2
NCH = 5
PARAM_NAMES = ("t_mask", "t_ox", "d_rec", "cd_top", "taper_r", "bow_amp", "bow_pos", "bow_w",
               "a2", "a3", "a4", "mask_dcd", "ell")
_SPEC_LO = np.array([15, 80, 0, 45, 0.45, 0, 0.15, 0.12, -2.5, -2.5, -2.5, -6, 0.88], np.float64)
_SPEC_HI = np.array([35, 140, 8, 80, 1.0, 12, 0.6, 0.30, 2.5, 2.5, 2.5, 8, 1.12], np.float64)

MODEL_FILE = "voxel_ocd.pt"
STATS_FILE = "voxel_ocd_stats.json"


def _voxel_mod():
    try:
        from ocdvox import voxel
        return voxel
    except Exception:  # pragma: no cover - only during early development
        return None


def _spectra_mod():
    try:
        from ocdvox import spectra
        return spectra
    except Exception:
        return None


def param_bounds():
    v = _voxel_mod()
    if v is not None and hasattr(v, "PARAM_LO"):
        return np.asarray(v.PARAM_LO, np.float64), np.asarray(v.PARAM_HI, np.float64)
    return _SPEC_LO.copy(), _SPEC_HI.copy()


def pick_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- symmetry
def _flip(a, axes):
    if isinstance(a, torch.Tensor):
        return torch.flip(a, dims=axes)
    return np.flip(a, axis=axes)


def symmetrize(frac):
    """Project (..., NY, NX, 4) fractions onto the x/y-mirror-symmetric subspace."""
    return 0.25 * (frac + _flip(frac, (-2,)) + _flip(frac, (-3,)) + _flip(frac, (-3, -2)))


def full_to_quadrant(frac, sym: bool = True):
    """(..., NZ, NY, NX, 4) -> (..., NZ, QY, QX, 4) corner quadrant iy<QY, ix<QX
    (index 0 = cell corner, index QX-1 touches the hole centre)."""
    f = symmetrize(frac) if sym else frac
    return f[..., :QY, :QX, :]


def quadrant_to_full(q):
    """Exact x/y mirror of a quadrant: (..., NZ, QY, QX, 4) -> (..., NZ, NY, NX, 4)."""
    if isinstance(q, torch.Tensor):
        qx = torch.cat([q, torch.flip(q, dims=(-2,))], dim=-2)
        return torch.cat([qx, torch.flip(qx, dims=(-3,))], dim=-3)
    qx = np.concatenate([q, q[..., ::-1, :]], axis=-2)
    return np.concatenate([qx, qx[..., ::-1, :, :]], axis=-3)


# --------------------------------------------------------------------------- noise model
def default_noise_torch(spec: torch.Tensor, gen: torch.Generator | None = None, level: float = 1.0):
    """Gaussian instrument noise (SPEC 4): R channels rel 0.2% + 0.0005 abs, N/C/S 0.002 abs."""
    sig = torch.empty_like(spec)
    sig[:, :2] = 0.002 * spec[:, :2].abs() + 0.0005
    sig[:, 2:] = 0.002
    eps = torch.randn(spec.shape, generator=gen, dtype=spec.dtype).to(spec.device)
    return spec + level * sig * eps


def make_noise_fn(kind: str = "auto", seed: int = 0):
    """Return noise_fn(spec_torch (B,5,W), level) -> noisy spec (same device).

    kind="auto": use ocdvox.spectra.add_noise(spec, rng, level) if it exists, else Gaussian.
    kind="gauss": always the built-in Gaussian model.  Any callable may be passed instead.
    """
    if callable(kind):
        return kind
    sp = _spectra_mod()
    if kind == "auto" and sp is not None and hasattr(sp, "add_noise"):
        rng = np.random.default_rng(seed)

        def fn(spec, level=1.0):
            x = spec.detach().cpu().double().numpy()
            try:
                y = np.asarray(sp.add_noise(x, rng, level=level))
                if y.shape != x.shape:
                    raise ValueError
            except Exception:
                y = np.stack([np.asarray(sp.add_noise(s, rng, level=level)) for s in x])
            return torch.as_tensor(y, dtype=spec.dtype).to(spec.device)

        fn.kind = "ocdvox.spectra.add_noise"
        return fn
    gen = torch.Generator().manual_seed(seed)

    def fn(spec, level=1.0):
        return default_noise_torch(spec, gen, level)

    fn.kind = "gauss(R:0.2%+5e-4, NCS:2e-3)"
    return fn


# --------------------------------------------------------------------------- data
def load_db(db: str = "data/db.npz", vox: str = "data/voxels.npy", max_n: int | None = None,
            chunk: int = 128, verbose: bool = True) -> dict:
    """Load the DB. Voxels (uint8 memmap) -> fractions v/255 renormalised to sum 1,
    symmetrised and reduced to the quadrant (N, NZ, QY, QX, 4) float16."""
    d = np.load(db, allow_pickle=False)
    spectra = np.asarray(d["spectra"], np.float32)
    params = np.asarray(d["params"], np.float32)
    split = np.asarray(d["split"]).astype(np.int8)
    wl = np.asarray(d["wavelengths"], np.float64) if "wavelengths" in d.files else None
    V = np.load(vox, mmap_mode="r")
    n = spectra.shape[0]
    if max_n is not None:
        n = min(n, int(max_n))
    if V.shape[0] < n or tuple(V.shape[1:]) != (NZ, NY, NX, NMAT):
        raise ValueError(f"voxels shape {V.shape} incompatible with N={n}, grid {(NZ, NY, NX, NMAT)}")
    if V.dtype != np.uint8:
        raise ValueError(f"voxels must be uint8, got {V.dtype}")
    vq = np.empty((n, NZ, QY, QX, NMAT), np.float16)
    asym = 0.0
    t0 = time.time()
    for i in range(0, n, chunk):
        f = V[i:min(i + chunk, n)].astype(np.float32) / 255.0
        f /= np.maximum(f.sum(-1, keepdims=True), 1e-6)
        s = symmetrize(f)
        asym = max(asym, float(np.abs(f - s).max()))
        vq[i:i + chunk] = s[..., :QY, :QX, :]
    if verbose:
        print(f"[load_db] N={n}  splits={np.bincount(split[:n], minlength=3).tolist()}  "
              f"max mirror asymmetry={asym:.4f}  ({time.time() - t0:.1f}s)")
    return dict(spectra=spectra[:n], params=params[:n], split=split[:n], wavelengths=wl,
                vq=vq, max_asym=asym, vox_path=vox, n=n)


# --------------------------------------------------------------------------- losses / metrics
def vox_loss(logits: torch.Tensor, target: torch.Tensor, w_dice: float = 0.5):
    """Soft cross-entropy (vs target fractions) + soft Dice. logits/target (B,4,Z,Y,X).
    Returns (loss, kl) where kl = CE - H(target) (0 for a perfect prediction)."""
    logp = Fn.log_softmax(logits, dim=1)
    ce = -(target * logp).sum(1).mean()
    ent = -(target * torch.log(target.clamp_min(1e-8))).sum(1).mean()
    p = logp.exp()
    red = (2, 3, 4)
    inter = (p * target).sum(red)
    den = p.sum(red) + target.sum(red)
    dice = 1.0 - ((2 * inter + 1.0) / (den + 1.0)).mean()
    return ce + w_dice * dice, (ce - ent).detach()


def soft_iou_t(p: torch.Tensor, t: torch.Tensor):
    """Soft IoU sum(min)/sum(max) per material (same definition as ocdvox.voxel.iou);
    p, t channels-last (B, ..., 4). Quadrant IoU == full-cell IoU (mirroring scales both sums)."""
    red = tuple(range(p.dim() - 1))
    mn = torch.minimum(p, t).sum(red)
    mx = torch.maximum(p, t).sum(red)
    return torch.where(mx > 0, mn / mx.clamp_min(1e-12), torch.ones_like(mx))


def clean_for_profile(frac, air_min: float = 0.02) -> np.ndarray:
    """SPEC v1.1: before extract_profile, symmetrize a *predicted* frac and zero tiny air
    fractions (< air_min), then renormalize -- stray air far from the centre would inflate
    the second moments."""
    f = symmetrize(np.asarray(frac, np.float64))
    air = f[..., 0]
    f[..., 0] = np.where(air < air_min, 0.0, air)
    s = f.sum(-1, keepdims=True)
    return (f / np.maximum(s, 1e-12)).astype(np.float32)


def extract_profile_pred(frac, air_min: float = 0.02) -> dict:
    """extract_profile of a predicted frac after the SPEC v1.1 clean-up."""
    v = _voxel_mod()
    return v.extract_profile(clean_for_profile(frac, air_min))


def profile_metrics(frac_pred: np.ndarray, frac_true: np.ndarray, air_min: float = 0.02) -> dict:
    """CD(z) RMSE [nm] (Dx, Dy, D_eq): extract_profile(clean(frac_pred)) vs extract_profile(frac_true)
    on full grids (B,NZ,NY,NX,4) (never vs diameter_profile, SPEC v1.1), over slices valid in
    both; plus film-thickness RMSE and validity mismatch."""
    v = _voxel_mod()
    if v is None:
        return {}
    pp = v.extract_profile(clean_for_profile(frac_pred, air_min))
    pt = v.extract_profile(frac_true)
    out = {}
    for k in ("Dx", "Dy", "D_eq"):
        a, b = np.asarray(pp[k]), np.asarray(pt[k])
        m = np.isfinite(a) & np.isfinite(b)
        out[f"cd_rmse_{k}"] = float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.any() else float("nan")
    zc = np.asarray(pt["z"])
    for k in ("D_eq",):  # excluding the recess (z<0) slices, where D_eq is volume-equivalent only
        a, b = np.asarray(pp[k])[..., zc > 0], np.asarray(pt[k])[..., zc > 0]
        m = np.isfinite(a) & np.isfinite(b)
        out[f"cd_rmse_{k}_zpos"] = float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.any() else float("nan")
    out["valid_mismatch"] = float(np.mean(np.asarray(pp["valid"]) != np.asarray(pt["valid"])))
    for k in ("t_mask", "t_ox", "d_rec", "top_z"):
        out[f"rmse_{k}"] = float(np.sqrt(np.mean((np.asarray(pp[k]) - np.asarray(pt[k])) ** 2)))
    return out


# --------------------------------------------------------------------------- networks
class SpecEncoder(nn.Module):
    """1D CNN over wavelength (channels = 5 spectra) + raw skip -> MLP."""

    def __init__(self, out_dim: int, n_wl: int = 49, width: int = 64, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(NCH, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, 2 * width, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(2 * width, width, 3, padding=1), nn.GELU(),
        )
        with torch.no_grad():
            nflat = self.conv(torch.zeros(1, NCH, n_wl)).numel()
        self.mlp = nn.Sequential(
            nn.Linear(nflat + NCH * n_wl, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, s):  # s (B,5,W) standardized
        h = self.conv(s).flatten(1)
        return self.mlp(torch.cat([h, s.flatten(1)], 1))


class VoxEncoder(nn.Module):
    """Slice-factorised voxel encoder: per-slice MLP (4*QY*QX -> code) then 1D convs along z.
    (3D convolutions run on slow fallback kernels on Apple CPU/MPS; matmuls are fast.)"""

    def __init__(self, zdim: int, c: int = 16, code: int = 48, hidden: int = 256):
        super().__init__()
        self.slice = nn.Sequential(nn.Linear(NMAT * QY * QX, hidden), nn.GELU(), nn.Linear(hidden, code), nn.GELU())
        self.zc = nn.Sequential(
            nn.Conv1d(code, 64, 3, padding=1), nn.GELU(),
            nn.Conv1d(64, 64, 4, stride=2, padding=1), nn.GELU(),    # NZ/2
            nn.Conv1d(64, 64, 4, stride=2, padding=1), nn.GELU(),    # NZ/4
        )
        self.fc = nn.Sequential(nn.Linear(64 * (NZ // 4), 256), nn.GELU(), nn.Linear(256, zdim))

    def forward(self, v):  # (B,4,NZ,QY,QX)
        B = v.shape[0]
        x = v.permute(0, 2, 1, 3, 4).reshape(B * NZ, -1)
        h = self.slice(x).view(B, NZ, -1).transpose(1, 2)        # (B, code, NZ)
        return self.fc(self.zc(h).flatten(1))


class VoxDecoder(nn.Module):
    """Factorised "MLP-to-slices" decoder: z -> per-slice codes (1D transposed convs along z,
    giving vertical coupling and slice position) -> shared per-slice MLP -> (B,4,NZ,QY,QX) logits.
    The structure is a stack of laterally patterned films, so a per-slice generator is the
    natural factorisation; matmul-only layers are ~10x faster than 3D (transposed) convs here.
    A separate aleatoric head on detached features gives log-variance of the fraction error."""

    def __init__(self, zdim: int, c: int = 16, code: int = 48, hidden: int = 256):
        super().__init__()
        assert NZ % 4 == 0
        self.nz0 = NZ // 4
        self.fc = nn.Sequential(nn.Linear(zdim, 256), nn.GELU(), nn.Linear(256, 64 * self.nz0), nn.GELU())
        self.zup = nn.Sequential(
            nn.ConvTranspose1d(64, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(64, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(64, code, 3, padding=1), nn.GELU(),
        )
        self.sl = nn.Sequential(nn.Linear(code, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Linear(hidden, NMAT * QY * QX)
        self.ale = nn.Sequential(nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, NMAT * QY * QX))

    def _to5d(self, x, B):  # (B*NZ, 4*QY*QX) -> (B, 4, NZ, QY, QX)
        return x.view(B, NZ, NMAT, QY, QX).permute(0, 2, 1, 3, 4)

    def forward(self, z, with_logvar: bool = False):
        B = z.shape[0]
        h = self.zup(self.fc(z).view(B, 64, self.nz0))          # (B, code, NZ)
        h = self.sl(h.transpose(1, 2).reshape(B * NZ, -1))      # (B*NZ, hidden)
        logits = self._to5d(self.head(h), B)
        if not with_logvar:
            return logits
        return logits, self._to5d(self.ale(h.detach()), B).clamp(-14.0, math.log(0.25))


class Surrogate(nn.Module):
    def __init__(self, zdim: int, n_wl: int = 49, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(zdim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, NCH * n_wl))

    def forward(self, z):
        return self.net(z)


@dataclass
class Config:
    zdim: int = 20
    n_heads: int = 4
    width: int = 16            # voxel conv base channels
    spec_width: int = 64
    hidden: int = 256
    dropout: float = 0.1
    epochs: int = 120
    batch: int = 64
    lr: float = 2e-3
    wd: float = 1e-4
    warmup_frac: float = 0.05
    noise_level: float = 1.0
    w_ae: float = 1.0
    w_vox: float = 1.0
    w_dice: float = 0.5
    w_match: float = 1.0
    w_F: float = 0.5
    w_ale: float = 0.05
    w_param: float = 1.0
    z_noise: float = 0.05
    z_l2: float = 1e-3
    refine_steps: int = 60
    refine_lr: float = 0.1
    refine_lam: float = 1.0
    seed: int = 0
    time_budget_s: float = 840.0
    cd_eval_n: int = 400
    decode_all: bool = False   # decode every ensemble head each step (else one random head/sample)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class VoxelOCDModel(nn.Module):
    """Container of all sub-networks + normalisation statistics; ``predict`` is the public API."""

    def __init__(self, cfg: Config | None = None, n_wl: int = 49):
        super().__init__()
        self.cfg = cfg or Config()
        c = self.cfg
        self.n_wl = n_wl
        self.ev = VoxEncoder(c.zdim, c.width)
        self.dec = VoxDecoder(c.zdim, c.width)
        self.heads = nn.ModuleList([SpecEncoder(c.zdim, n_wl, c.spec_width, c.hidden, c.dropout)
                                    for _ in range(c.n_heads)])
        self.F = Surrogate(c.zdim, n_wl, c.hidden)
        self.preg = SpecEncoder(len(PARAM_NAMES), n_wl, c.spec_width, c.hidden, c.dropout)
        lo, hi = param_bounds()
        # statistics (filled by train_all / load); stored as buffers -> device moves are automatic
        self.register_buffer("mu", torch.zeros(NCH, n_wl))          # spectrum mean per (c,w)
        self.register_buffer("sd", torch.ones(NCH, 1))               # spectrum std per channel
        self.register_buffer("sig_noise", torch.ones(NCH * n_wl))    # noise std, standardized units
        self.register_buffer("sig_F", torch.zeros(NCH * n_wl))       # surrogate rms error, std. units
        self.register_buffer("sig_z", torch.ones(c.zdim))            # latent error of Es vs Ev
        self.register_buffer("ale_scale", torch.ones(()))            # post-hoc variance calibration
        self.register_buffer("plo", torch.tensor(lo, dtype=torch.float32))
        self.register_buffer("phi", torch.tensor(hi, dtype=torch.float32))
        self.meta = {}

    # ---- helpers
    @property
    def device(self):
        return self.mu.device

    def standardize(self, spec: torch.Tensor) -> torch.Tensor:
        return (spec - self.mu) / self.sd

    def encode_spectra(self, s_std: torch.Tensor) -> torch.Tensor:
        """(B,5,W) standardized -> (K,B,zdim)."""
        return torch.stack([h(s_std) for h in self.heads])

    def decode(self, z: torch.Tensor, with_logvar: bool = False):
        """z (B,zdim) -> quadrant fractions channels-last (B,NZ,QY,QX,4) [, aleatoric var]."""
        out = self.dec(z, with_logvar)
        if with_logvar:
            lg, lv = out
            return lg.softmax(1).permute(0, 2, 3, 4, 1), (self.ale_scale * lv.exp()).permute(0, 2, 3, 4, 1)
        return out.softmax(1).permute(0, 2, 3, 4, 1)

    def weights_W(self):
        return 1.0 / (self.sig_noise ** 2 + self.sig_F ** 2)

    # ---- latent refinement
    def refine_latent(self, s_std_flat: torch.Tensor, z0: torch.Tensor, steps=None, lam=None, lr=None):
        """MAP refinement of latents z0 (..., zdim) against standardized flat spectra (B, 5W)
        (broadcast over leading ensemble dim). Returns (z_best, J0, Jbest, chi2_0, chi2_best)
        where chi2 = mean_w r^2 W (per sample, noise+surrogate-normalised residual)."""
        steps = self.cfg.refine_steps if steps is None else steps
        lam = self.cfg.refine_lam if lam is None else lam
        lr = self.cfg.refine_lr if lr is None else lr
        W = self.weights_W()
        sz = self.sig_z
        req = [p.requires_grad for p in self.F.parameters()]
        for p in self.F.parameters():
            p.requires_grad_(False)
        delta = torch.zeros_like(z0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)

        def obj(d):
            z = z0 + d * sz
            r = self.F(z) - s_std_flat
            data = 0.5 * (r * r * W).sum(-1)
            prior = 0.5 * lam * (d * d).sum(-1)
            return data + prior, (r * r * W).mean(-1)

        with torch.enable_grad():
            J0, chi0 = obj(delta)
            J0, chi0 = J0.detach(), chi0.detach()
            best_J, best_d, best_chi = J0.clone(), delta.detach().clone(), chi0.clone()
            for _ in range(steps):
                opt.zero_grad()
                J, chi = obj(delta)
                with torch.no_grad():
                    better = J < best_J
                    best_J = torch.where(better, J, best_J)
                    best_chi = torch.where(better, chi, best_chi)
                    best_d = torch.where(better[..., None], delta, best_d)
                J.sum().backward()
                opt.step()
            with torch.no_grad():
                J, chi = obj(delta)
                better = J < best_J
                best_J = torch.where(better, J, best_J)
                best_chi = torch.where(better, chi, best_chi)
                best_d = torch.where(better[..., None], delta.detach(), best_d)
        for p, r in zip(self.F.parameters(), req):
            p.requires_grad_(r)
        return (z0 + best_d * sz).detach(), J0, best_J, chi0, best_chi

    # ---- inference
    @torch.no_grad()
    def predict(self, spectra, refine: bool = True, n_tta: int = 0, batch: int = 128,
                steps=None, lam=None, return_quadrant: bool = False, seed: int = 0) -> dict:
        """spectra (B,5,W) or (5,W) raw (un-standardized, as measured).

        Returns numpy dict:
          frac (B,NZ,NY,NX,4) ensemble-mean fractions (sum 1, exactly x/y mirror symmetric)
          frac_std (B,NZ,NY,NX,4) total std = sqrt(ensemble var + aleatoric var [+ TTA var])
          frac_std_epi, frac_std_ale  components
          params_hat (B,13) baseline regression (physical units)
          z (B,K,zdim) encoder latents; z_refined (B,K,zdim) (== z if refine=False)
          chi2_before, chi2_after (B,) surrogate residual mean(r^2 W) (head-averaged)
        """
        self.eval()
        dev = self.device
        S = np.asarray(spectra, np.float32)
        single = S.ndim == 2
        if single:
            S = S[None]
        noise_fn = make_noise_fn("auto", seed) if n_tta > 0 else None
        out = {k: [] for k in ("frac", "frac_std", "frac_std_epi", "frac_std_ale", "params_hat", "z",
                               "z_refined", "chi2_before", "chi2_after")}
        K = len(self.heads)
        for i in range(0, S.shape[0], batch):
            s_raw = torch.as_tensor(S[i:i + batch], device=dev)
            B = s_raw.shape[0]
            s_std = self.standardize(s_raw)
            z0 = self.encode_spectra(s_std)  # (K,B,d)
            if refine:
                zr, _, _, c0, c1 = self.refine_latent(s_std.flatten(1), z0, steps, lam)
            else:
                zr = z0
                W = self.weights_W()
                r = self.F(z0) - s_std.flatten(1)
                c0 = c1 = (r * r * W).mean(-1)
            fr, av = self.decode(zr.reshape(K * B, -1), with_logvar=True)
            fr = fr.reshape(K, B, *fr.shape[1:])
            av = av.reshape(K, B, *av.shape[1:])
            mean = fr.mean(0)
            var_epi = fr.var(0, unbiased=False)
            var_ale = av.mean(0)
            var_tot = var_epi + var_ale
            if n_tta > 0:
                acc = []
                for _ in range(n_tta):
                    sn = self.standardize(noise_fn(s_raw, self.cfg.noise_level))
                    zt = self.encode_spectra(sn)
                    if refine:
                        zt = self.refine_latent(sn.flatten(1), zt, steps, lam)[0]
                    acc.append(self.decode(zt.reshape(K * B, -1)).reshape(K, B, *fr.shape[2:]).mean(0))
                var_tot = var_tot + torch.stack(acc).var(0, unbiased=False)
            p = torch.sigmoid(self.preg(s_std))
            out["frac"].append(mean)
            out["frac_std"].append(var_tot.sqrt())
            out["frac_std_epi"].append(var_epi.sqrt())
            out["frac_std_ale"].append(var_ale.sqrt())
            out["params_hat"].append(self.plo + p * (self.phi - self.plo))
            out["z"].append(z0.transpose(0, 1))
            out["z_refined"].append(zr.transpose(0, 1))
            out["chi2_before"].append(c0.mean(0))
            out["chi2_after"].append(c1.mean(0))
        res = {k: torch.cat(v).float().cpu().numpy() for k, v in out.items()}
        if not return_quadrant:
            for k in ("frac", "frac_std", "frac_std_epi", "frac_std_ale"):
                res[k] = quadrant_to_full(res[k])
                res[k] = np.ascontiguousarray(res[k])
        if single:
            res = {k: v[0] for k, v in res.items()}
        return res

    # ---- persistence
    def stats_dict(self) -> dict:
        return dict(config=asdict(self.cfg), n_wl=self.n_wl, materials=MATERIALS, param_names=PARAM_NAMES,
                    grid=dict(NZ=NZ, NY=NY, NX=NX, QY=QY, QX=QX),
                    mu=self.mu.cpu().tolist(), sd=self.sd.cpu().flatten().tolist(),
                    sig_noise=self.sig_noise.cpu().tolist(), sig_F=self.sig_F.cpu().tolist(),
                    sig_z=self.sig_z.cpu().tolist(), ale_scale=float(self.ale_scale), param_lo=self.plo.cpu().tolist(),
                    param_hi=self.phi.cpu().tolist(), meta=self.meta)

    def save(self, out_dir: str = "models/"):
        os.makedirs(out_dir, exist_ok=True)
        sd = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        torch.save(dict(state_dict=sd, config=asdict(self.cfg), n_wl=self.n_wl), os.path.join(out_dir, MODEL_FILE))
        with open(os.path.join(out_dir, STATS_FILE), "w") as f:
            json.dump(self.stats_dict(), f, indent=1)

    @classmethod
    def load(cls, out_dir: str = "models/", device: str = "cpu") -> "VoxelOCDModel":
        ck = torch.load(os.path.join(out_dir, MODEL_FILE), map_location="cpu", weights_only=True)
        m = cls(Config.from_dict(ck["config"]), ck["n_wl"])
        m.load_state_dict(ck["state_dict"])
        p = os.path.join(out_dir, STATS_FILE)
        if os.path.exists(p):
            with open(p) as f:
                m.meta = json.load(f).get("meta", {})
        return m.to(pick_device(device)).eval()


_CACHE = {}


def predict(spectra, model_dir: str = "models/", refine: bool = True, device: str = "cpu", **kw) -> dict:
    """Module-level convenience: loads (and caches) models/ then VoxelOCDModel.predict."""
    key = (os.path.abspath(model_dir), device)
    if key not in _CACHE:
        _CACHE[key] = VoxelOCDModel.load(model_dir, device)
    return _CACHE[key].predict(spectra, refine=refine, **kw)


# --------------------------------------------------------------------------- training
def _lr_at(step, total, base, warm):
    w = max(1, int(warm * total))
    if step < w:
        return base * (step + 1) / w
    t = min(1.0, (step - w) / max(1, total - w))
    return base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t)))


def _to_vc(vq_batch: torch.Tensor) -> torch.Tensor:
    """(B,NZ,QY,QX,4) half -> (B,4,NZ,QY,QX) float32."""
    return vq_batch.float().permute(0, 4, 1, 2, 3).contiguous()


@torch.no_grad()
def _evaluate(model, S_raw, VQ, Pn, idx, noise_fn, cfg, dev, refine=False, full_metrics=False, bs=128):
    """Validation / test metrics on index set idx (noisy inputs, fixed noise seed)."""
    model.eval()
    K = len(model.heads)
    tot = dict(vox=0.0, kl=0.0, zerr=0.0, Ferr=0.0, perr=0.0, chi0=0.0, chi1=0.0)
    inter = torch.zeros(NMAT, device=dev)
    mn_s = torch.zeros(NMAT, device=dev)
    mx_s = torch.zeros(NMAT, device=dev)
    preds, trues = [], []
    n = 0
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        v = VQ[b].to(dev)
        vc = _to_vc(v)
        s = S_raw[b].to(dev)
        s_n = model.standardize(noise_fn(s, cfg.noise_level))
        s_c = model.standardize(s).flatten(1)
        zv = model.ev(vc)
        zs = model.encode_spectra(s_n)
        if refine:
            zs, _, _, c0, c1 = model.refine_latent(s_n.flatten(1), zs)
            tot["chi0"] += float(c0.mean(0).sum())
            tot["chi1"] += float(c1.mean(0).sum())
        fr = model.decode(zs.reshape(K * len(b), -1)).reshape(K, len(b), NZ, QY, QX, NMAT).mean(0)
        frc = fr.permute(0, 4, 1, 2, 3)
        lv, kl = vox_loss(torch.log(frc.clamp_min(1e-8)), vc, cfg.w_dice)
        tot["vox"] += float(lv) * len(b)
        tot["kl"] += float(kl) * len(b)
        tot["zerr"] += float(((zs.mean(0) - zv) ** 2).mean(1).sum())
        tot["Ferr"] += float(((model.F(zv) - s_c) ** 2).mean(1).sum())
        p = torch.sigmoid(model.preg(s_n))
        tot["perr"] += float(((p - Pn[b].to(dev)) ** 2).mean(1).sum())
        t = v.float()
        mn_s += torch.minimum(fr, t).sum((0, 1, 2, 3))
        mx_s += torch.maximum(fr, t).sum((0, 1, 2, 3))
        if full_metrics:
            preds.append(fr.cpu().numpy())
            trues.append(t.cpu().numpy())
        n += len(b)
    res = {k: v / max(n, 1) for k, v in tot.items()}
    res["zerr"] = math.sqrt(res["zerr"])
    res["Ferr"] = math.sqrt(res["Ferr"])
    res["param_rmse_norm"] = math.sqrt(res.pop("perr"))
    if not refine:
        res.pop("chi0"), res.pop("chi1")
    iou = (mn_s / mx_s.clamp_min(1e-12)).cpu().numpy()
    res["iou"] = {m: float(x) for m, x in zip(MATERIALS, iou)}
    res["iou"]["mean"] = float(iou.mean())
    if full_metrics:
        fp = quadrant_to_full(np.concatenate(preds))
        ft = quadrant_to_full(np.concatenate(trues))
        res.update(profile_metrics(fp, ft))
    return res


def train_all(db: str = "data/db.npz", vox: str = "data/voxels.npy", out: str = "models/",
              log_path: str | None = "results/train_log.json", device: str = "auto",
              max_n: int | None = None, verbose: bool = True, **overrides):
    """Train all networks jointly; save best (val voxel loss) model to ``out``; write train log.
    Returns (model, log)."""
    cfg = Config(**overrides)
    set_seed(cfg.seed)
    dev = pick_device(device)
    T0 = time.time()
    data = load_db(db, vox, max_n=max_n, verbose=verbose)
    t_load = time.time() - T0
    split = data["split"]
    itr, iva, ite = (np.where(split == k)[0] for k in (0, 1, 2))
    if len(itr) == 0 or len(iva) == 0:
        raise ValueError("need non-empty train and val splits")
    n_wl = data["spectra"].shape[-1]
    model = VoxelOCDModel(cfg, n_wl).to(dev)
    noise_fn = make_noise_fn("auto", cfg.seed)

    # ---- normalisation statistics: TRAIN split only
    Str = data["spectra"][itr].astype(np.float64)
    mu = Str.mean(0)
    sd = (Str - mu).std(axis=(0, 2), keepdims=False)[:, None] + 1e-8
    model.mu.copy_(torch.tensor(mu, dtype=torch.float32))
    model.sd.copy_(torch.tensor(sd, dtype=torch.float32))
    # empirical noise std (instrument model) over a train subset, in standardized units
    sub = torch.as_tensor(data["spectra"][itr[:512]])
    diffs = torch.stack([noise_fn(sub, cfg.noise_level) - sub for _ in range(8)])
    sig_n = diffs.double().pow(2).mean((0, 1)).sqrt().numpy() / sd
    model.sig_noise.copy_(torch.tensor(sig_n.reshape(-1), dtype=torch.float32))

    lo, hi = param_bounds()
    Pn = torch.tensor(np.clip((data["params"] - lo) / (hi - lo), 0, 1), dtype=torch.float32)
    S_all = torch.as_tensor(data["spectra"])
    VQ = torch.from_numpy(data["vq"])  # float16, CPU (moved per batch)
    # keep the train voxels on the device if it is an accelerator (float16: ~10 kB/sample... x4)
    VQ_dev = VQ.to(dev) if dev.type != "cpu" else VQ
    S_dev = S_all.to(dev)
    Pn_dev = Pn.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    ale_ids = {id(p) for p in model.dec.ale.parameters()}
    ale_params = list(model.dec.ale.parameters())
    main_params = [p for p in model.parameters() if id(p) not in ale_ids]
    steps_per_epoch = max(1, len(itr) // cfg.batch)
    epochs = cfg.epochs
    total = epochs * steps_per_epoch
    g = torch.Generator().manual_seed(cfg.seed)
    K = cfg.n_heads
    log = dict(config=asdict(cfg), device=str(dev), n_train=int(len(itr)), n_val=int(len(iva)),
               n_test=int(len(ite)), noise_model=getattr(noise_fn, "kind", "custom"),
               max_mirror_asymmetry=data["max_asym"], t_load_s=t_load, epochs=[])
    best = (float("inf"), None, -1)
    best_p = (float("inf"), None, -1)
    step = 0
    T_train = time.time()
    ep = 0
    while ep < epochs:
        model.train()
        te = time.time()
        perm = itr[torch.randperm(len(itr), generator=g).numpy()]
        acc = dict(loss=0.0, ae=0.0, vox=0.0, kl_s=0.0, match=0.0, F=0.0, ale=0.0, param=0.0)
        nb = 0
        for bi in range(steps_per_epoch):
            b = torch.as_tensor(perm[bi * cfg.batch:(bi + 1) * cfg.batch], device=dev)
            for gp in opt.param_groups:
                gp["lr"] = _lr_at(step, total, cfg.lr, cfg.warmup_frac)
            vc = _to_vc(VQ_dev[b] if dev.type != "cpu" else VQ[b.cpu()])
            s = S_dev[b]
            s_in = model.standardize(noise_fn(s, cfg.noise_level))
            s_c = model.standardize(s).flatten(1)
            B = vc.shape[0]
            zv = model.ev(vc)
            zvn = zv + cfg.z_noise * torch.randn_like(zv)
            l_ae, _ = vox_loss(model.dec(zvn), vc, cfg.w_dice)
            zs = model.encode_spectra(s_in)                       # (K,B,d)
            l_match = ((zs - zv.detach()) ** 2).mean()
            if cfg.decode_all:
                zp = zs.reshape(K * B, -1)
                vt = vc.repeat(K, 1, 1, 1, 1)
            else:
                kidx = torch.randint(0, K, (B,), device=dev)
                zp = zs[kidx, torch.arange(B, device=dev)]
                vt = vc
            lg, lv = model.dec(zp, with_logvar=True)
            l_vox, kl_s = vox_loss(lg, vt, cfg.w_dice)
            err2 = (lg.detach().softmax(1) - vt) ** 2
            l_ale = 0.5 * (err2 * torch.exp(-lv) + lv).mean()
            l_F = ((model.F(zvn) - s_c) ** 2).mean()
            l_p = ((torch.sigmoid(model.preg(s_in)) - Pn_dev[b]) ** 2).mean()
            l_z = (zv ** 2).mean()
            loss = (cfg.w_ae * l_ae + cfg.w_vox * l_vox + cfg.w_match * l_match + cfg.w_F * l_F
                    + cfg.w_ale * l_ale + cfg.w_param * l_p + cfg.z_l2 * l_z)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # aleatoric head clipped separately: its NLL gradients must not rescale the rest
            torch.nn.utils.clip_grad_norm_(main_params, 5.0)
            torch.nn.utils.clip_grad_norm_(ale_params, 5.0)
            opt.step()
            step += 1
            nb += 1
            for k, val in (("loss", loss), ("ae", l_ae), ("vox", l_vox), ("kl_s", kl_s), ("match", l_match),
                           ("F", l_F), ("ale", l_ale), ("param", l_p)):
                acc[k] += float(val.detach())
        tr = {k: v / nb for k, v in acc.items()}
        t_ep = time.time() - te
        tv = time.time()
        val_noise = make_noise_fn("auto", 12345)  # fixed val noise realisation every epoch
        va = _evaluate(model, S_all, VQ, Pn, iva, val_noise, cfg, dev)
        t_val = time.time() - tv
        rec = dict(epoch=ep, train=tr, val=va, t_epoch_s=t_ep, t_val_s=t_val,
                   lr=opt.param_groups[0]["lr"], elapsed_s=time.time() - T_train)
        log["epochs"].append(rec)
        if va["vox"] < best[0]:
            best = (va["vox"], copy.deepcopy({k: v.detach().clone() for k, v in model.state_dict().items()}), ep)
        if va["param_rmse_norm"] < best_p[0]:  # baseline regressor: its own early stopping
            best_p = (va["param_rmse_norm"], {k: v.detach().clone() for k, v in model.preg.state_dict().items()}, ep)
        if verbose:
            print(f"ep {ep:3d}  loss {tr['loss']:.4f}  ae {tr['ae']:.4f}  vox {tr['vox']:.4f}  "
                  f"match {tr['match']:.4f}  F {tr['F']:.4f}  par {tr['param']:.4f} | val vox {va['vox']:.4f} "
                  f"KL {va['kl']:.4f} IoU {va['iou']['mean']:.4f} zerr {va['zerr']:.3f} Ferr {va['Ferr']:.3f} "
                  f"prmse {va['param_rmse_norm']:.4f}  [{t_ep:.1f}s+{t_val:.1f}s]", flush=True)
        ep += 1
        # time budget: shrink the schedule once the per-epoch cost is known
        if ep == 1 and cfg.time_budget_s:
            per = (time.time() - T_train)
            max_ep = max(2, int(cfg.time_budget_s * 0.85 / per))
            if max_ep < epochs:
                if verbose:
                    print(f"[budget] {per:.1f}s/epoch -> epochs {epochs} -> {max_ep}")
                epochs = max_ep
                total = epochs * steps_per_epoch
                log["epochs_reduced_to"] = epochs
    log["t_train_s"] = time.time() - T_train
    log["best_epoch"] = best[2]
    log["best_epoch_param_baseline"] = best_p[2]
    model.load_state_dict(best[1])
    model.preg.load_state_dict(best_p[1])

    # ---- calibration on the validation split (Es latent error, surrogate error)
    model.eval()
    with torch.no_grad():
        zv_l, zs_l, Fe_l = [], [], []
        cal_noise = make_noise_fn("auto", 999)
        for i in range(0, len(iva), 256):
            b = iva[i:i + 256]
            vc = _to_vc(VQ[b].to(dev))
            s = S_all[b].to(dev)
            zv = model.ev(vc)
            zs = model.encode_spectra(model.standardize(cal_noise(s, cfg.noise_level)))
            zv_l.append(zv)
            zs_l.append(zs - zv[None])
            Fe_l.append(model.F(zv) - model.standardize(s).flatten(1))
        zerr = torch.cat(zs_l, 1)
        model.sig_z.copy_(zerr.pow(2).mean((0, 1)).sqrt().clamp_min(1e-3))
        model.sig_F.copy_(torch.cat(Fe_l).pow(2).mean(0).sqrt())
        zv_all = torch.cat(zv_l)
        # aleatoric variance calibration: E[err^2] = E[var_epi + a * var_ale] on val (noisy inputs)
        model.ale_scale.fill_(1.0)
        e2 = ve = va_ = 0.0
        for i in range(0, len(iva), 128):
            b = iva[i:i + 128]
            t = VQ[b].to(dev).float()
            zs = model.encode_spectra(model.standardize(cal_noise(S_all[b].to(dev), cfg.noise_level)))
            fr, av = model.decode(zs.reshape(K * len(b), -1), with_logvar=True)
            fr = fr.reshape(K, len(b), *fr.shape[1:])
            av = av.reshape(K, len(b), *av.shape[1:])
            mfr = fr.mean(0)
            e2 += float(((mfr - t) ** 2).sum())
            ve += float(fr.var(0, unbiased=False).sum())
            va_ += float(av.mean(0).sum())
        a_s = max(e2 - ve, 0.0) / max(va_, 1e-12)
        model.ale_scale.fill_(a_s)
    log["calibration"] = dict(sig_z=model.sig_z.cpu().tolist(), latent_std=zv_all.std(0).cpu().tolist(),
                              sig_F_mean=float(model.sig_F.mean()), sig_noise_mean=float(model.sig_noise.mean()),
                              ale_scale=float(model.ale_scale))

    # ---- final metrics (val + test), with and without refinement, incl. CD(z) via extract_profile
    tf = time.time()
    fin = {}
    for name, idx in (("val", iva), ("test", ite)):
        if len(idx) == 0:
            continue
        idx = idx[:cfg.cd_eval_n]
        nf = make_noise_fn("auto", 777)
        fin[name] = dict(direct=_evaluate(model, S_all, VQ, Pn, idx, nf, cfg, dev, refine=False, full_metrics=True))
        nf = make_noise_fn("auto", 777)
        fin[name]["refined"] = _evaluate(model, S_all, VQ, Pn, idx, nf, cfg, dev, refine=True, full_metrics=True)
        fin[name]["baseline_params"] = _baseline_param_metrics(model, S_all, data["params"], VQ, idx, dev, cfg)
    log["final"] = fin
    log["t_final_eval_s"] = time.time() - tf
    log["t_total_s"] = time.time() - T0
    model.meta = dict(trained=time.strftime("%Y-%m-%d %H:%M:%S"), db=os.path.abspath(db), best_epoch=best[2],
                      n_train=int(len(itr)), noise_model=log["noise_model"])
    model.cpu()
    model.save(out)
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w") as f:
            json.dump(_jsonable(log), f, indent=1)
    if verbose:
        print(f"[done] total {log['t_total_s']:.1f}s  (train {log['t_train_s']:.1f}s)  best epoch {best[2]}")
    return model.to(dev), log


@torch.no_grad()
def _baseline_param_metrics(model, S_all, params, VQ, idx, dev, cfg):
    """Baseline (spectrum -> 13 params) accuracy; its voxelization is compared with the truth
    through the same profile metrics so that the voxel model and the baseline are comparable."""
    nf = make_noise_fn("auto", 777)
    s = S_all[idx].to(dev)
    p = torch.sigmoid(model.preg(model.standardize(nf(s, cfg.noise_level))))
    ph = (model.plo + p * (model.phi - model.plo)).cpu().numpy().astype(np.float64)
    pt = np.asarray(params[idx], np.float64)
    res = dict(param_rmse={n: float(np.sqrt(np.mean((ph[:, j] - pt[:, j]) ** 2))) for j, n in enumerate(PARAM_NAMES)})
    v = _voxel_mod()
    if v is not None:
        fp = np.stack([v.voxelize(x) for x in ph])
        ft = quadrant_to_full(VQ[idx].float().numpy())
        res.update(profile_metrics(fp, ft))
        res["iou"] = v.iou(fp, ft)
    return res


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o
