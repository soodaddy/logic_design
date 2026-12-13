"""Train the Voxel-OCD inverse model (spectrum -> material voxels) + baseline param regressor.

Usage (from the project root):
    .venv/bin/python scripts/02_train.py --db data/db.npz --vox data/voxels.npy --out models/ \
        --epochs 120 --device auto

Writes models/voxel_ocd.pt, models/voxel_ocd_stats.json and results/train_log.json
(per-epoch losses, val voxel IoU, final val/test CD(z) RMSE via ocdvox.voxel.extract_profile,
with and without latent refinement, and the 13-parameter baseline).
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import ml  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/db.npz")
    ap.add_argument("--vox", default="data/voxels.npy")
    ap.add_argument("--out", default="models/")
    ap.add_argument("--log", default="results/train_log.json")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--zdim", type=int, default=20)
    ap.add_argument("--heads", type=int, default=4, help="deep-ensemble size of spectrum encoders")
    ap.add_argument("--decode-all", action="store_true", help="decode all ensemble heads every step (slower)")
    ap.add_argument("--noise-level", type=float, default=1.0)
    ap.add_argument("--device", default="auto", help="auto|cpu|mps|cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-n", type=int, default=None, help="use only the first N DB samples (debug)")
    ap.add_argument("--time-budget", type=float, default=840.0,
                    help="training wall-time budget [s]; epochs are reduced after epoch 1 if needed (0 = off)")
    ap.add_argument("--cd-eval-n", type=int, default=400, help="max val/test samples for final CD(z) metrics")
    a = ap.parse_args(argv)

    os.chdir(ROOT)
    model, log = ml.train_all(
        db=a.db, vox=a.vox, out=a.out, log_path=a.log, device=a.device, max_n=a.max_n,
        epochs=a.epochs, batch=a.batch, lr=a.lr, zdim=a.zdim, n_heads=a.heads,
        noise_level=a.noise_level, decode_all=a.decode_all, seed=a.seed, time_budget_s=a.time_budget, cd_eval_n=a.cd_eval_n,
    )
    fin = log.get("final", {})
    for split, d in fin.items():
        for mode in ("direct", "refined"):
            m = d[mode]
            print(f"[{split}/{mode}] IoU mean {m['iou']['mean']:.4f}  CD_eq RMSE {m.get('cd_rmse_D_eq', float('nan')):.2f} nm"
                  f"  Dx {m.get('cd_rmse_Dx', float('nan')):.2f}  Dy {m.get('cd_rmse_Dy', float('nan')):.2f}"
                  + (f"  chi2 {m['chi0']:.2f}->{m['chi1']:.2f}" if 'chi0' in m else ""))
        b = d["baseline_params"]
        if "cd_rmse_D_eq" in b:
            print(f"[{split}/baseline-params] IoU mean {b['iou']['mean']:.4f}  CD_eq RMSE {b['cd_rmse_D_eq']:.2f} nm"
                  f"  Dx {b['cd_rmse_Dx']:.2f}  Dy {b['cd_rmse_Dy']:.2f}")
    print(f"log -> {a.log}; model -> {a.out}")


if __name__ == "__main__":
    main()
