"""DRAM BCAT spectrum / voxel database generation (SPEC v3.0 D2, owner: OCD expert).

    generate(n, seed, workers, out="data/dram/db.npz", vox_out=None, harmonics=None, ...)

Same format and machinery as the GAA DB (ocdvox.gaa_database, structure-generic; this module only binds the
DRAM modules dram_geometry / dram_spectra):
  out (db.npz):
    spectra     (N, 5, W)  float32  noise-free RCWA spectra (dram_spectra.simulate_layers(dram_voxel.optical_layers(
                                    voxelize(p))) on the FLOAT voxels; noise is added by the consumer with
                                    dram_spectra.add_noise)
    params      (N, 13)    float32  generator parameters (dram_geometry.PARAM_NAMES order)
    wavelengths (W,), param_names (13,), channels (5,), materials (4,)
    split       (N,)       int8     0 train / 1 val / 2 test (~80/10/10, seeded)
    n_layers    (N,)       int16    number of optical sub-layers (cost indicator, ~82-108)
    seed, harmonics, factorization, symmetry, layering, sec_per_sample  (metadata)
  vox_out (data/dram/voxels.npy): uint8 (N, 50, 32, 32, 4) = round(frac * 255) (open_memmap)

Reproducibility: params = dram_geometry.sample_params(default_rng(seed), n) rounded to float32 (the simulation
uses the rounded values, so stored params reproduce stored spectra exactly; a row that the rounding pushes
across a constraint is redrawn from default_rng(seed + 2)); split from default_rng(seed + 1).  Each row depends
only on its params -> independent of workers / resumption.  Resumable: `<out>.partial.npz` checkpoint every
`checkpoint_every` samples (same n, seed, harmonics, layering).

Progress (manager tool scripts/progress.py, default project = dram): every `progress_every` samples
`python3 scripts/progress.py set db run --frac f --note "i/N, 경과, 예상 남은 시간"`; done / fail at the end.
progress_stage=None disables it (tests / smoke runs).

Parallelism: multiprocessing spawn pool, BLAS/OpenMP threads forced to 1 in the workers.
Cost (DRAM (3, 2) + symmetry, ~100 optical layers): see benchmark() and reports/dram_metrology_expert.md.
"""
from __future__ import annotations

from ocdvox import gaa_database as _gdb
from ocdvox.gaa_database import default_vox_path, report_progress  # noqa: F401  (re-export)

GEOMETRY, SPECTRA = "ocdvox.dram_geometry", "ocdvox.dram_spectra"
DEFAULT_OUT = "data/dram/db.npz"


def sample_db_params(n: int, seed: int):
    """Generator parameters (n, 13) as stored (float32-rounded, all physically valid)."""
    return _gdb.sample_db_params(n, seed, GEOMETRY)


def generate(n: int, seed: int = 0, workers: int = 8, out: str = DEFAULT_OUT, vox_out: str | None = None,
             harmonics=None, checkpoint_every: int = 200, resume: bool = True, log_every: int = 50,
             progress_stage: str | None = "db", progress_every: int = 50, verbose: bool = True) -> dict:
    """Generate the DRAM DB (module docstring). Returns an info dict (also `<out>.log.json`)."""
    return _gdb.generate(n, seed, workers, out=out, vox_out=vox_out, harmonics=harmonics,
                         checkpoint_every=checkpoint_every, resume=resume, log_every=log_every,
                         progress_stage=progress_stage, progress_every=progress_every, verbose=verbose,
                         geometry=GEOMETRY, spectra=SPECTRA, tag="dram-db")


def benchmark(n: int = 16, workers: int = 8, seed: int = 123, harmonics=None) -> dict:
    """Time n samples (no files written). est_4000_min = 4000 x wall / n."""
    return _gdb.benchmark(n, workers, seed, harmonics, geometry=GEOMETRY, spectra=SPECTRA)
