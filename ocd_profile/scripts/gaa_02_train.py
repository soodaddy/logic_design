"""Train the GAA Voxel-OCD model (spectrum -> material voxels (48,32,32,5)) + 15-parameter baseline.

Usage (project root):
    .venv/bin/python scripts/gaa_02_train.py --db data/gaa/db.npz --vox data/gaa/voxels.npy \
        --out models/gaa/ --device auto --time-budget 1320

Writes models/gaa/gaa_ml.pt, models/gaa/gaa_ml_stats.json and results/gaa/train_log.json (per-epoch
losses, val KL / profile MSE / IoU / latent & surrogate errors, periodic logic-metric monitor, and the
final val/test logic-metric errors vs true_metrics for: voxel floor, auto-encoder floor, direct,
refined, parameter baseline).  Progress: scripts/progress.py "train" stage (every --progress-every
epochs, at most once per 20 s); --no-progress disables it.
"""
from __future__ import annotations

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")   # shared machine (manager: CPU threads 1-2, training on MPS)
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import gaa_geometry as G  # noqa: E402
from ocdvox import gaa_ml  # noqa: E402


def make_progress(every: int, enabled: bool):
    last = [0.0]
    script = os.path.join(ROOT, "scripts", "progress.py")

    def call(status, frac, note):
        if not enabled:
            return
        subprocess.run([sys.executable, script, "set", "train", status, "--frac", f"{frac:.3f}", "--note", note],
                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False)

    count = [0]

    def cb(frac, note):
        """frac: training progress 0..1 over the three stages; note e.g. 'ae epoch 40/300, val 0.0123'."""
        count[0] += 1
        now = time.time()
        if count[0] % every != 0 or now - last[0] < 20.0:
            return
        last[0] = now
        call("run", 0.9 * frac, note)   # last 10 % = calibration + final evaluation

    cb.call = call
    return cb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/gaa/db.npz")
    ap.add_argument("--vox", default="data/gaa/voxels.npy")
    ap.add_argument("--out", default="models/gaa/")
    ap.add_argument("--log", default="results/gaa/train_log.json")
    ap.add_argument("--epochs", type=int, default=600, help="max epochs of stage A (auto-encoder)")
    ap.add_argument("--epochs-enc", type=int, default=400, help="max epochs of stage B (encoders -> latents)")
    ap.add_argument("--epochs-e2e", type=int, default=200, help="max epochs of stage C (end-to-end)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--zdim", type=int, default=24)
    ap.add_argument("--decoder", default="band", choices=["band", "raster", "dense"],
                    help="voxel decoder head: row-prototype mixture (band), strip/band rasteriser (raster), free logits (dense)")
    ap.add_argument("--dec-rank", type=int, default=5, help="row prototypes per slice (band decoder)")
    ap.add_argument("--heads", type=int, default=4, help="deep-ensemble size of spectrum encoders")
    ap.add_argument("--w-prof", type=float, default=0.3, help="weight of the differentiable profile loss [1/nm^2]")
    ap.add_argument("--noise-level", type=float, default=1.0)
    ap.add_argument("--device", default="auto", help="auto|cpu|mps|cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads")
    ap.add_argument("--max-n", type=int, default=None, help="use only the first N DB samples (debug)")
    ap.add_argument("--time-budget", type=float, default=1320.0,
                    help="training wall-time budget [s] (final evaluation excluded); epochs are reduced after "
                         "epoch 2 if needed (0 = off)")
    ap.add_argument("--eval-n", type=int, default=400, help="val/test samples for the final logic-metric evaluation")
    ap.add_argument("--monitor-every", type=int, default=10)
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--progress-every", type=int, default=5)
    ap.add_argument("--no-progress", action="store_true")
    a = ap.parse_args(argv)

    os.chdir(ROOT)
    prog = make_progress(a.progress_every, not a.no_progress)
    prog.call("run", 0.0, "ML 학습 시작 (데이터 로드)")
    try:
        model, log = gaa_ml.train_all(
            db=a.db, vox=a.vox, out=a.out, epochs=a.epochs, device=a.device, time_budget=a.time_budget,
            log_path=a.log, max_n=a.max_n, progress=prog, final_eval=not a.no_final_eval,
            batch=a.batch, lr=a.lr, zdim=a.zdim, n_heads=a.heads, decoder=a.decoder, dec_rank=a.dec_rank, w_prof=a.w_prof, noise_level=a.noise_level,
            epochs_enc=a.epochs_enc, epochs_e2e=a.epochs_e2e, seed=a.seed, torch_threads=a.threads, eval_n=a.eval_n, monitor_every=a.monitor_every,
        )
    except Exception:
        prog.call("fail", 0.0, "ML 학습 실패 (로그 확인)")
        raise
    fin = log.get("final", {})
    note = f"{log['t_total_s'] / 60:.1f} min"
    if "test" in fin and "direct" in fin["test"]:
        m = fin["test"]["direct"]["metrics"]
        note += f", test Lg_gap2 3σ {m['Lg_gap2'].get('s3', float('nan')):.2f} nm"
    prog.call("done", 1.0, note)
    for split, d in fin.items():
        print(f"== {split}")
        for mode in ("vox_floor", "ae_floor", "direct", "refined", "baseline"):
            if mode in d:
                print(f"[{split}/{mode}]\n" + gaa_ml.format_metric_table(d[mode], list(gaa_ml.REPORT_METRICS)))
    print(f"log -> {a.log}; model -> {a.out}")


if __name__ == "__main__":
    main()
