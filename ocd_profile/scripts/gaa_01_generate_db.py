"""Generate the GAA RCWA spectrum + voxel database (SPEC v2.0 G3).

Usage (from the project root):
    .venv/bin/python scripts/gaa_01_generate_db.py --n 4000 --seed 0 --workers 8
        -> data/gaa/db.npz, data/gaa/voxels.npy  (resumable: re-run the same command after an interruption;
           progress -> scripts/progress.py stage 'db' every 50 samples)
    .venv/bin/python scripts/gaa_01_generate_db.py --bench 16 --workers 8          # timing only, no files
    .venv/bin/python scripts/gaa_01_generate_db.py --n 16 --out data/gaa/db_smoke.npz --no-progress
        -> data/gaa/voxels_smoke.npy
Harmonics default = ocdvox.gaa_spectra.HARMONICS.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import gaa_database  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--out", default="data/gaa/db.npz")
    ap.add_argument("--vox", default=None, help="voxel file (default: derived from --out, data/gaa/voxels.npy)")
    ap.add_argument("--harmonics", type=int, nargs=2, default=None, help="default: gaa_spectra.HARMONICS")
    ap.add_argument("--checkpoint-every", type=int, default=200)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--progress-stage", default="db", help="scripts/progress.py stage to update (default db)")
    ap.add_argument("--progress-every", type=int, default=50)
    ap.add_argument("--no-progress", action="store_true", help="do not touch the progress display")
    ap.add_argument("--bench", type=int, default=0, help="benchmark this many samples and exit")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if a.bench:
        r = gaa_database.benchmark(a.bench, a.workers, harmonics=a.harmonics)
        print(json.dumps(r, indent=1))
        return
    gaa_database.generate(a.n, a.seed, a.workers, out=a.out, vox_out=a.vox, harmonics=a.harmonics,
                          checkpoint_every=a.checkpoint_every, resume=not a.no_resume,
                          progress_stage=None if a.no_progress else a.progress_stage,
                          progress_every=a.progress_every)


if __name__ == "__main__":
    main()
