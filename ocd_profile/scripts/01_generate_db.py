"""Generate the RCWA spectrum + voxel database (SPEC section 4).

Usage (from the project root):
    .venv/bin/python scripts/01_generate_db.py --n 4000 --seed 0 --workers 8
        -> data/db.npz, data/voxels.npy   (resumable: re-run the same command after an interruption)
    .venv/bin/python scripts/01_generate_db.py --bench 16 --workers 8     # timing only, no files
    .venv/bin/python scripts/01_generate_db.py --n 64 --out data/db_smoke.npz   # -> data/voxels_smoke.npy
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

from ocdvox import database  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--out", default="data/db.npz")
    ap.add_argument("--vox", default=None, help="voxel file (default: derived from --out, data/voxels.npy)")
    ap.add_argument("--harmonics", type=int, nargs=2, default=(2, 2))
    ap.add_argument("--checkpoint-every", type=int, default=200)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="benchmark this many samples and exit")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if a.bench:
        r = database.benchmark(a.bench, a.workers, harmonics=a.harmonics)
        print(json.dumps(r, indent=1))
        return
    database.generate(a.n, a.seed, a.workers, out=a.out, vox_out=a.vox, harmonics=a.harmonics,
                      checkpoint_every=a.checkpoint_every, resume=not a.no_resume)


if __name__ == "__main__":
    main()
