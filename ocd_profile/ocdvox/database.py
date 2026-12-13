"""Spectrum / voxel database generation (SPEC section 4).

    generate(n, seed, workers, out="data/db.npz", vox_out=None, ...)

Outputs
  out (db.npz):
    spectra     (N, 5, W) float32   noise-free RCWA spectra (noise is added on the fly by the
                                    consumer with ocdvox.spectra.add_noise)
    params      (N, 13)  float32    generator parameters (PARAM_NAMES order)
    wavelengths (W,)     float64
    param_names (13,)    unicode
    channels    (5,)     unicode
    split       (N,)     int8       0 train / 1 val / 2 test  (random ~80/10/10, seeded)
    seed, harmonics, sec_per_sample (metadata scalars / arrays)
  vox_out (voxels.npy):  uint8 (N, NZ, NY, NX, 4) = round(frac * 255), same row order
                         (written through np.lib.format.open_memmap)

Reproducibility: params are drawn as voxel.sample_params(default_rng(seed), n) up front, the
split from an independent stream default_rng(seed + 1).  Each row depends only on its
params, so the result is independent of the number of workers and of resumption.

Resumable: progress (spectra + done mask) is checkpointed to `<out>.partial.npz` every
`checkpoint_every` samples; voxels are written directly into the memmap.  Re-running the same
command (same n, seed) continues where it stopped.  The checkpoint is removed at the end.

Parallelism: multiprocessing (spawn) pool; BLAS/OpenMP threads are forced to 1 in the
workers (env vars set before the workers import numpy, plus threadpoolctl if available).
"""
from __future__ import annotations

import json
import os
import sys
import time

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def set_single_thread_env():
    for k in _THREAD_VARS:
        os.environ[k] = "1"


import numpy as np  # noqa: E402


def _worker_init():
    set_single_thread_env()
    try:  # numpy may already be imported in a forked child
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def _work(args):
    i, p, harmonics = args
    from ocdvox import spectra, voxel
    t0 = time.perf_counter()
    f = voxel.voxelize(p)
    s = spectra.simulate_spectrum(f, harmonics=harmonics)
    vox = np.rint(np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)
    return i, s.astype(np.float32), vox, time.perf_counter() - t0


def default_vox_path(out: str) -> str:
    """data/db.npz -> data/voxels.npy, data/db_smoke.npz -> data/voxels_smoke.npy,
    other.npz -> other_voxels.npy."""
    d, b = os.path.split(out)
    stem = os.path.splitext(b)[0]
    name = ("voxels" + stem[2:] if stem.startswith("db") else stem + "_voxels") + ".npy"
    return os.path.join(d, name)


def make_split(n: int, seed: int, frac=(0.8, 0.1, 0.1)) -> np.ndarray:
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(n)
    n_tr = int(round(frac[0] * n))
    n_va = int(round(frac[1] * n))
    split = np.full(n, 2, np.int8)
    split[perm[:n_tr]] = 0
    split[perm[n_tr:n_tr + n_va]] = 1
    return split


def generate(n: int, seed: int = 0, workers: int = 8, out: str = "data/db.npz", vox_out: str | None = None,
             harmonics=(2, 2), checkpoint_every: int = 200, resume: bool = True, log_every: int = 50,
             verbose: bool = True) -> dict:
    """Generate the DB (see module docstring). Returns a small info dict (also saved as
    `<out>.log.json`)."""
    from ocdvox import spectra, voxel

    set_single_thread_env()
    n = int(n)
    vox_out = vox_out or default_vox_path(out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    harmonics = tuple(int(h) for h in harmonics)
    # W5: simulate from the float32-rounded params that are stored, so params reproduce spectra exactly
    params = voxel.sample_params(np.random.default_rng(seed), n).astype(np.float32).astype(np.float64)
    split = make_split(n, seed)
    W = spectra.WAVELENGTHS.size
    shape_v = (n, voxel.NZ, voxel.NY, voxel.NX, len(voxel.MATERIALS))
    part = out + ".partial.npz"

    spec = np.zeros((n, spectra.N_CH, W), np.float32)
    done = np.zeros(n, bool)
    if resume and os.path.exists(part) and os.path.exists(vox_out):
        ck = np.load(part)
        if int(ck["n"]) == n and int(ck["seed"]) == seed and tuple(ck["harmonics"]) == harmonics:
            spec[:] = ck["spectra"]
            done[:] = ck["done"]
            V = np.lib.format.open_memmap(vox_out, mode="r+")
            if V.shape != shape_v:
                raise ValueError("existing voxel file has a different shape; delete it or use resume=False")
            if verbose:
                print(f"[db] resuming: {done.sum()}/{n} done", flush=True)
        else:
            V = np.lib.format.open_memmap(vox_out, mode="w+", dtype=np.uint8, shape=shape_v)
    else:
        V = np.lib.format.open_memmap(vox_out, mode="w+", dtype=np.uint8, shape=shape_v)

    todo = [(int(i), params[i], harmonics) for i in np.flatnonzero(~done)]
    t_start = time.time()
    cpu_times = []

    def checkpoint():
        V.flush()
        np.savez(part, spectra=spec, done=done, n=n, seed=seed, harmonics=np.array(harmonics))

    n_new = 0
    if todo:
        if workers <= 1:
            _worker_init()
            it = map(_work, todo)
            pool = None
        else:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            pool = ctx.Pool(workers, initializer=_worker_init)
            it = pool.imap_unordered(_work, todo, chunksize=2)
        try:
            for i, s, vx, dt in it:
                spec[i] = s
                V[i] = vx
                done[i] = True
                cpu_times.append(dt)
                n_new += 1
                if n_new % checkpoint_every == 0:
                    checkpoint()
                if verbose and (n_new % log_every == 0 or n_new == len(todo)):
                    el = time.time() - t_start
                    rate = n_new / el
                    eta = (len(todo) - n_new) / max(rate, 1e-9)
                    print(f"[db] {done.sum():6d}/{n}  {el:7.1f}s elapsed  {el / n_new:.3f} s/sample wall  "
                          f"{np.mean(cpu_times):.2f} s/sample/worker  ETA {eta / 60:.1f} min", flush=True)
        except BaseException:
            checkpoint()
            if pool is not None:
                pool.terminate()
            raise
        if pool is not None:
            pool.close()
            pool.join()

    if not done.all():
        checkpoint()
        raise RuntimeError(f"incomplete DB: {done.sum()}/{n}")
    V.flush()
    del V
    wall = time.time() - t_start
    info = dict(n=n, seed=seed, workers=workers, harmonics=list(harmonics), factorization=spectra.FACTORIZATION, layering=spectra.LAYERING, wall_s=round(wall, 2),
                new_samples=n_new, wall_s_per_sample=round(wall / max(n_new, 1), 4),
                cpu_s_per_sample=round(float(np.mean(cpu_times)), 4) if cpu_times else None,
                split_counts=np.bincount(split, minlength=3).tolist(), out=out, vox_out=vox_out,
                spectra_finite=bool(np.isfinite(spec).all()), python=sys.version.split()[0])
    np.savez(out, spectra=spec, params=params.astype(np.float32), wavelengths=spectra.WAVELENGTHS,
             param_names=np.array(voxel.PARAM_NAMES), channels=np.array(spectra.CHANNELS),
             split=split, seed=np.int64(seed), harmonics=np.array(harmonics),
             factorization=np.array(spectra.FACTORIZATION), layering=np.array(spectra.LAYERING),
             sec_per_sample=np.float64(info["cpu_s_per_sample"] or np.nan))
    with open(out + ".log.json", "w") as fh:
        json.dump(info, fh, indent=1)
    if os.path.exists(part):
        os.remove(part)
    if verbose:
        print(f"[db] done: {n} samples in {wall / 60:.1f} min -> {out}, {vox_out}", flush=True)
    return info


def benchmark(n: int = 16, workers: int = 8, seed: int = 123, harmonics=(2, 2)) -> dict:
    """Time n samples (no files written). Returns wall s/sample and per-worker s/sample."""
    from ocdvox import voxel
    set_single_thread_env()
    # W5: simulate from the float32-rounded params that are stored, so params reproduce spectra exactly
    params = voxel.sample_params(np.random.default_rng(seed), n).astype(np.float32).astype(np.float64)
    todo = [(i, params[i], tuple(harmonics)) for i in range(n)]
    t0 = time.time()
    if workers <= 1:
        _worker_init()
        res = list(map(_work, todo))
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers, initializer=_worker_init) as pool:
            res = list(pool.imap_unordered(_work, todo, chunksize=1))
    wall = time.time() - t0
    cpu = np.array([r[3] for r in res])
    return dict(n=n, workers=workers, wall_s=wall, wall_s_per_sample=wall / n,
                cpu_s_per_sample_mean=float(cpu.mean()), cpu_s_per_sample_min=float(cpu.min()),
                cpu_s_per_sample_max=float(cpu.max()))
