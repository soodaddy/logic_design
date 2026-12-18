"""GAA spectrum / voxel database generation (SPEC v2.0 G3, owner: OCD expert).

    generate(n, seed, workers, out="data/gaa/db.npz", vox_out=None, harmonics=None, ...)

Same format and machinery as ocdvox.database (contact hole):
  out (db.npz):
    spectra     (N, 5, W)  float32  noise-free RCWA spectra (gaa_spectra.simulate_spectrum of the
                                    stored voxels' exact fractions; noise added by the consumer with
                                    gaa_spectra.add_noise)
    params      (N, 15)    float32  generator parameters (gaa_geometry.PARAM_NAMES order)
    wavelengths (W,), param_names (15,), channels (5,), materials (5,)
    split       (N,)       int8     0 train / 1 val / 2 test (~80/10/10, seeded)
    n_layers    (N,)       int16    number of optical sub-layers (cost indicator)
    seed, harmonics, factorization, layering, sec_per_sample  (metadata)
  vox_out (data/gaa/voxels.npy): uint8 (N, 48, 32, 32, 5) = round(frac * 255) (open_memmap)

Reproducibility: params = gaa_geometry.sample_params(default_rng(seed), n) rounded to float32 (the
simulation uses the rounded values, so stored params reproduce stored spectra exactly; the rare row
that the rounding pushes across a constraint is redrawn from default_rng(seed + 2)); split from
default_rng(seed + 1).  Each row depends only on its params -> independent of workers / resumption.

Resumable: `<out>.partial.npz` checkpoint every `checkpoint_every` samples (same n, seed, harmonics).

Progress display (SPEC v2.0 manager tool scripts/progress.py): every `progress_every` samples
`python3 scripts/progress.py set <progress_stage> run --frac f --note "i/N, ..."`; done at the end,
fail on an exception.  progress_stage=None disables it (tests / smoke runs).

Parallelism: multiprocessing spawn pool, BLAS/OpenMP threads forced to 1 in the workers.

Structure-generic (SPEC v3.0 D2): `geometry` / `spectra` = module names (default the GAA modules).  The spectra
module must provide voxel_module() (-> voxelize / optical_layers), simulate_layers, HARMONICS, WAVELENGTHS, N_CH,
CHANNELS, FACTORIZATION, SYMMETRY, layering(); the geometry module sample_params, constraint_ok, PARAM_NAMES,
MATERIALS, NZ, NY, NX, N_MAT.  ocdvox.dram_database calls generate / benchmark with the DRAM modules.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from ocdvox.database import _worker_init, make_split, set_single_thread_env  # noqa: F401  (shared machinery)

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROGRESS_SCRIPT = os.path.join(ROOT, "scripts", "progress.py")


def default_vox_path(out: str) -> str:
    """data/gaa/db.npz -> data/gaa/voxels.npy, data/gaa/db_smoke.npz -> data/gaa/voxels_smoke.npy."""
    d, b = os.path.split(out)
    stem = os.path.splitext(b)[0]
    name = ("voxels" + stem[2:] if stem.startswith("db") else stem + "_voxels") + ".npy"
    return os.path.join(d, name)


def report_progress(stage, status, frac=None, note=None):
    """Update the manager's progress file (never raises: progress display must not kill a run)."""
    if not stage:
        return
    cmd = ["python3", PROGRESS_SCRIPT, "set", stage, status]
    if frac is not None:
        cmd += ["--frac", f"{float(frac):.4f}"]
    if note is not None:
        cmd += ["--note", note]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False)
    except Exception:
        pass


def _fmt_dur(s):
    s = max(0.0, float(s))
    if s < 90:
        return f"{s:.0f}초"
    if s < 5400:
        return f"{s / 60:.0f}분"
    return f"{s / 3600:.1f}시간"


GAA_GEOMETRY, GAA_SPECTRA = "ocdvox.gaa_geometry", "ocdvox.gaa_spectra"


def _mod(name):
    import importlib
    return importlib.import_module(name)


def sample_db_params(n: int, seed: int, geometry: str = GAA_GEOMETRY) -> np.ndarray:
    """Generator parameters (n, P) as stored (float32-rounded, all physically valid)."""
    G = _mod(geometry)
    P = G.sample_params(np.random.default_rng(seed), n).astype(np.float32).astype(np.float64)
    bad = ~G.constraint_ok(P)
    if bad.any():
        rng2 = np.random.default_rng(seed + 2)
        for i in np.flatnonzero(bad):
            while True:
                q = G.sample_params(rng2).astype(np.float32).astype(np.float64)
                if G.constraint_ok(q[None])[0]:
                    P[i] = q
                    break
    return P


def _work(args):
    i, p, harmonics = args[:3]
    gs = _mod(args[3] if len(args) > 3 else GAA_SPECTRA)
    t0 = time.perf_counter()
    gv = gs.voxel_module()
    f = gv.voxelize(p)
    fl, th = gv.optical_layers(f)
    s = gs.simulate_layers(fl, th, harmonics=harmonics)
    vox = np.rint(np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)
    return i, s.astype(np.float32), vox, len(th), time.perf_counter() - t0


def generate(n: int, seed: int = 0, workers: int = 8, out: str = "data/gaa/db.npz", vox_out: str | None = None,
             harmonics=None, checkpoint_every: int = 200, resume: bool = True, log_every: int = 50,
             progress_stage: str | None = "db", progress_every: int = 50, verbose: bool = True,
             geometry: str = GAA_GEOMETRY, spectra: str = GAA_SPECTRA, tag: str = "gaa-db") -> dict:
    """Generate the GAA DB (see module docstring). Returns an info dict (also `<out>.log.json`)."""
    G = _mod(geometry)
    gs = _mod(spectra)

    set_single_thread_env()
    n = int(n)
    vox_out = vox_out or default_vox_path(out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    harmonics = tuple(int(h) for h in (gs.HARMONICS if harmonics is None else harmonics))
    layering = gs.layering()
    params = sample_db_params(n, seed, geometry)
    split = make_split(n, seed)
    W = gs.WAVELENGTHS.size
    shape_v = (n, G.NZ, G.NY, G.NX, G.N_MAT)
    part = out + ".partial.npz"

    spec = np.zeros((n, gs.N_CH, W), np.float32)
    nlay = np.zeros(n, np.int16)
    done = np.zeros(n, bool)
    V = None
    if resume and os.path.exists(part) and os.path.exists(vox_out):
        ck = np.load(part)
        if (int(ck["n"]) == n and int(ck["seed"]) == seed and tuple(ck["harmonics"]) == harmonics
                and str(ck["layering"]) == layering):
            spec[:] = ck["spectra"]
            done[:] = ck["done"]
            nlay[:] = ck["n_layers"]
            V = np.lib.format.open_memmap(vox_out, mode="r+")
            if V.shape != shape_v:
                raise ValueError("existing voxel file has a different shape; delete it or use resume=False")
            if verbose:
                print(f"[{tag}] resuming: {done.sum()}/{n} done", flush=True)
    if V is None:
        V = np.lib.format.open_memmap(vox_out, mode="w+", dtype=np.uint8, shape=shape_v)

    todo = [(int(i), params[i], harmonics, spectra) for i in np.flatnonzero(~done)]
    t_start = time.time()
    cpu_times = []

    def checkpoint():
        V.flush()
        np.savez(part, spectra=spec, done=done, n_layers=nlay, n=n, seed=seed, harmonics=np.array(harmonics),
                 layering=np.array(layering))

    report_progress(progress_stage, "run", done.mean(), f"{done.sum()}/{n} 시작 (harmonics {harmonics}, {workers} workers)")
    n_new = 0
    pool = None
    try:
        if todo:
            if workers <= 1:
                _worker_init()
                it = map(_work, todo)
            else:
                import multiprocessing as mp
                pool = mp.get_context("spawn").Pool(workers, initializer=_worker_init)
                it = pool.imap_unordered(_work, todo, chunksize=1)
            for i, s, vx, nl, dt in it:
                spec[i] = s
                V[i] = vx
                nlay[i] = nl
                done[i] = True
                cpu_times.append(dt)
                n_new += 1
                if n_new % checkpoint_every == 0:
                    checkpoint()
                last = n_new == len(todo)
                el = time.time() - t_start
                eta = (len(todo) - n_new) * el / n_new
                if verbose and (n_new % log_every == 0 or last):
                    print(f"[{tag}] {done.sum():6d}/{n}  {el:7.1f}s elapsed  {el / n_new:.3f} s/sample wall  "
                          f"{np.mean(cpu_times):.2f} s/sample/worker  ETA {eta / 60:.1f} min", flush=True)
                if progress_stage and (n_new % progress_every == 0) and not last:
                    report_progress(progress_stage, "run", done.mean(),
                                    f"{done.sum()}/{n}, 경과 {_fmt_dur(el)}, 예상 남은 시간 {_fmt_dur(eta)}")
            if pool is not None:
                pool.close()
                pool.join()
                pool = None
    except BaseException as exc:
        checkpoint()
        if pool is not None:
            pool.terminate()
        report_progress(progress_stage, "fail", done.mean(),
                        f"{done.sum()}/{n} 에서 중단 ({type(exc).__name__}); 같은 명령으로 재개 가능")
        raise

    if not done.all():
        checkpoint()
        report_progress(progress_stage, "fail", done.mean(), f"미완료 {done.sum()}/{n}")
        raise RuntimeError(f"incomplete DB: {done.sum()}/{n}")
    V.flush()
    del V
    wall = time.time() - t_start
    finite = bool(np.isfinite(spec).all())
    info = dict(n=n, seed=seed, workers=workers, harmonics=list(harmonics), factorization=gs.FACTORIZATION,
                symmetry=bool(gs.SYMMETRY),
                layering=layering, wall_s=round(wall, 2), new_samples=n_new,
                wall_s_per_sample=round(wall / max(n_new, 1), 4),
                cpu_s_per_sample=round(float(np.mean(cpu_times)), 4) if cpu_times else None,
                n_layers=dict(min=int(nlay.min()), median=float(np.median(nlay)), max=int(nlay.max())),
                split_counts=np.bincount(split, minlength=3).tolist(), out=out, vox_out=vox_out,
                spectra_finite=finite, structure=geometry,
                python=sys.version.split()[0], finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    np.savez(out, spectra=spec, params=params.astype(np.float32), wavelengths=gs.WAVELENGTHS,
             param_names=np.array(G.PARAM_NAMES), channels=np.array(gs.CHANNELS), materials=np.array(G.MATERIALS),
             split=split, n_layers=nlay, seed=np.int64(seed), harmonics=np.array(harmonics),
             factorization=np.array(gs.FACTORIZATION), symmetry=np.bool_(gs.SYMMETRY), layering=np.array(layering),
             sec_per_sample=np.float64(info["cpu_s_per_sample"] or np.nan))
    if geometry == GAA_GEOMETRY:
        info["res_w_zero_frac"] = float(np.mean(params[:, 14] == 0))
    with open(out + ".log.json", "w") as fh:
        json.dump(info, fh, indent=1)
    if os.path.exists(part):
        os.remove(part)
    report_progress(progress_stage, "done", 1.0,
                    f"{n}개 완료, {_fmt_dur(wall)} ({info['cpu_s_per_sample']} s/샘플/코어, {workers} workers)"
                    + ("" if finite else " — 경고: 비유한 스펙트럼"))
    if verbose:
        print(f"[{tag}] done: {n} samples in {wall / 60:.1f} min -> {out}, {vox_out}", flush=True)
    return info


def benchmark(n: int = 16, workers: int = 8, seed: int = 123, harmonics=None, geometry: str = GAA_GEOMETRY,
              spectra: str = GAA_SPECTRA) -> dict:
    """Time n samples (no files written)."""
    gs = _mod(spectra)
    set_single_thread_env()
    harmonics = tuple(int(h) for h in (gs.HARMONICS if harmonics is None else harmonics))
    params = sample_db_params(n, seed, geometry)
    todo = [(i, params[i], harmonics, spectra) for i in range(n)]
    t0 = time.time()
    if workers <= 1:
        _worker_init()
        res = list(map(_work, todo))
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers, initializer=_worker_init) as pool:
            res = list(pool.imap_unordered(_work, todo, chunksize=1))
    wall = time.time() - t0
    cpu = np.array([r[4] for r in res])
    nl = np.array([r[3] for r in res])
    return dict(n=n, workers=workers, harmonics=list(harmonics), symmetry=bool(gs.SYMMETRY), wall_s=wall, wall_s_per_sample=wall / n,
                cpu_s_per_sample_mean=float(cpu.mean()), cpu_s_per_sample_min=float(cpu.min()),
                cpu_s_per_sample_max=float(cpu.max()), n_layers_median=float(np.median(nl)),
                est_4000_min=float(4000 * wall / n / 60))
