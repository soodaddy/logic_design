"""PRIVATE test helper of the ML expert (NOT part of the pipeline, NOT physics).

Builds a small fake database with the exact SPEC layout so that ocdvox/ml.py and
scripts/02_train.py can be debugged end-to-end before the real RCWA database exists:

    <out>/db.npz      spectra (N,5,49) f32, params (N,13) f32, wavelengths (49,),
                      param_names (13,), split (N,) int8 {0 train, 1 val, 2 test}
    <out>/voxels.npy  uint8 (N,NZ,NY,NX,4) = round(frac*255)

Voxels come from ocdvox.voxel (real geometry). The spectrum is a *fake*, smooth,
nonlinear function of low-order per-slice Fourier moments of the voxel fractions with
a depth-dependent interference phase -- it only mimics the identifiability structure
(zero-order + first Fourier orders observable, fine detail not) of the real optics.

Usage: .venv/bin/python scripts/_fake_data.py --n 1500 --out <scratch dir>
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocdvox import voxel as V  # noqa: E402

WL = np.linspace(250.0, 850.0, 49)


def _features(frac: np.ndarray) -> np.ndarray:
    """(n,NZ,NY,NX,4) -> (n,NZ,8): slice means of 4 materials + 1st/2nd Fourier cos of air in x,y."""
    x = (np.arange(V.NX) + 0.5) / V.NX
    c1 = np.cos(2 * np.pi * x)
    c2 = np.cos(4 * np.pi * x)
    m = frac.mean(axis=(2, 3))  # (n,NZ,4)
    air = frac[..., 0]
    fx1 = (air.mean(axis=2) * c1).mean(-1)
    fy1 = (air.mean(axis=3) * c1).mean(-1)
    fx2 = (air.mean(axis=2) * c2).mean(-1)
    fy2 = (air.mean(axis=3) * c2).mean(-1)
    return np.concatenate([m, np.stack([fx1, fy1, fx2, fy2], -1)], -1)


def fake_spectra(f: np.ndarray, seed: int = 1234) -> np.ndarray:
    """f = _features(frac) for the WHOLE set (normalisation uses set statistics)."""
    rng = np.random.default_rng(seed)
    n = f.shape[0]
    zc = V.z_centers()
    # per-feature "index contrast" and interference phase 4*pi*n*z/lambda
    nfe = f.shape[-1]
    phase = 4 * np.pi * 1.6 * (zc[:, None] + 20.0) / WL[None, :]  # (NZ,W)
    out = np.empty((n, 5, WL.size), np.float64)
    for c in range(5):
        a = rng.normal(size=(nfe,)) * np.array([1, 1.5, 1.2, 1.4, 3, 3, 2, 2])
        if c == 1:  # Ryy weights y-moment more than x
            a[4], a[5] = a[5], a[4]
        ph = rng.uniform(0, 2 * np.pi, size=nfe)
        g = np.cos(phase[None, :, :] + ph[:, None, None])  # (nfe,NZ,W)
        lin = np.einsum("nkf,f,fkw->nw", f, a, g) / np.sqrt(V.NZ)
        lin2 = np.einsum("nkf,f,fkw->nw", f, a[::-1], np.sin(0.5 * phase)[None] + 0 * g) / np.sqrt(V.NZ)
        y = lin + 0.3 * lin * lin2
        y = (y - y.mean()) / (y.std() + 1e-9)
        if c < 2:
            out[:, c] = 0.05 + 0.4 / (1 + np.exp(-0.8 * y))
        else:
            out[:, c] = 0.9 * np.tanh(0.6 * y + 0.3 * (c - 3))
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    P = V.sample_params(rng, a.n).astype(np.float32)
    fr = np.lib.format.open_memmap(os.path.join(a.out, "voxels.npy"), mode="w+", dtype=np.uint8,
                                   shape=(a.n, V.NZ, V.NY, V.NX, 4))
    feats = []
    ch = 250
    for i in range(0, a.n, ch):
        f = V.voxelize_batch(P[i:i + ch])
        fr[i:i + ch] = np.round(f * 255).astype(np.uint8)
        feats.append(_features(f))
    fr.flush()
    S = fake_spectra(np.concatenate(feats))
    u = rng.random(a.n)
    split = np.where(u < 0.8, 0, np.where(u < 0.9, 1, 2)).astype(np.int8)
    np.savez(os.path.join(a.out, "db.npz"), spectra=S, params=P, wavelengths=WL,
             param_names=np.array(V.PARAM_NAMES), split=split)
    print(f"fake db: {a.n} samples -> {a.out}; split counts {np.bincount(split)}")


if __name__ == "__main__":
    main()
