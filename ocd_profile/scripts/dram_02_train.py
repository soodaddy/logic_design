"""Train the DRAM Voxel-OCD model (spectrum -> material voxels (50,32,32,4)) + 13-parameter baseline.

Usage (project root):
    .venv/bin/python scripts/dram_02_train.py --db data/dram/db.npz --vox data/dram/voxels.npy \
        --out models/dram/ --device auto --time-budget 1500

Writes models/dram/dram_ml.pt, models/dram/dram_ml_stats.json and results/dram/train_log.json (per-epoch
losses, val KL / profile+depth-integral loss / IoU / latent & surrogate errors, periodic DRAM-metric
monitor, calibration, and the final val/test DRAM-metric errors vs true_metrics ("fine") and vs the voxel
truth ("vs_voxel", SPEC D1) for: voxel floor, auto-encoder floor, direct, refined, parameter baseline;
plus an out-of-distribution split of test (parameters at the range edges vs core)).
Progress: scripts/progress.py "train" stage of the dram project; --no-progress disables it.
"""
from __future__ import annotations

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")   # shared machine: CPU threads 1-2, training on MPS
import json
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from ocdvox import dram_ml  # noqa: E402
from ocdvox.ml import _jsonable  # noqa: E402


def make_progress(stage: str, every: int, enabled: bool):
    last = [0.0]
    count = [0]
    script = os.path.join(ROOT, "scripts", "progress.py")

    def call(status, frac, note):
        if not enabled or not os.path.exists(script):
            return
        subprocess.run([sys.executable, script, "set", stage, status, "--frac", f"{frac:.3f}", "--note", note],
                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False)

    def cb(frac, note):
        count[0] += 1
        now = time.time()
        if count[0] % every != 0 or now - last[0] < 20.0:
            return
        last[0] = now
        call("run", 0.9 * frac, note)   # last 10 % = calibration + final evaluation

    cb.call = call
    return cb


def ood_report(model, db: str, n: int, edge: float) -> dict:
    """OOD check on the test split (noisy spectra, fixed seed): metric errors for samples with at least one
    parameter in the outer `edge` fraction of its range vs the rest."""
    d = np.load(db)
    idx = np.where(np.asarray(d["split"]) == 2)[0][:n]
    if len(idx) == 0:
        return {}
    S = np.asarray(d["spectra"][idx], np.float64)
    rng = np.random.default_rng(4242)
    try:
        from ocdvox import spectra as sp
        S = np.stack([sp.add_noise(s, rng) for s in S])
        noise = "spectra.add_noise"
    except Exception:  # pragma: no cover
        noise = "none"
    r = dram_ml.ood_errors(model, S.astype(np.float32), np.asarray(d["params"][idx], np.float64), edge=edge)
    r["noise"] = noise
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/dram/db.npz")
    ap.add_argument("--vox", default="data/dram/voxels.npy")
    ap.add_argument("--out", default="models/dram/")
    ap.add_argument("--log", default="results/dram/train_log.json")
    ap.add_argument("--epochs", type=int, default=600, help="max epochs of stage A (auto-encoder)")
    ap.add_argument("--epochs-enc", type=int, default=400, help="max epochs of stage B (encoders -> latents)")
    ap.add_argument("--epochs-e2e", type=int, default=200, help="max epochs of stage C (end-to-end)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--zdim", type=int, default=24)
    ap.add_argument("--decoder", default="band", choices=["band", "raster", "dense"])
    ap.add_argument("--dec-rank", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4, help="deep-ensemble size of spectrum encoders")
    ap.add_argument("--w-prof", type=float, default=0.3, help="per-slice profile loss weight [1/nm^2]")
    ap.add_argument("--w-int", type=float, default=0.1, help="depth-integral loss weight [1/nm^2] (0 = off)")
    ap.add_argument("--noise-level", type=float, default=1.0)
    ap.add_argument("--device", default="auto", help="auto|cpu|mps|cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads")
    ap.add_argument("--max-n", type=int, default=None, help="use only the first N DB samples (debug)")
    ap.add_argument("--time-budget", type=float, default=1500.0,
                    help="training wall-time budget [s] (final evaluation excluded); 0 = epochs only")
    ap.add_argument("--eval-n", type=int, default=400)
    ap.add_argument("--ood-edge", type=float, default=0.025, help="OOD split: outer fraction of each parameter range")
    ap.add_argument("--monitor-every", type=int, default=10)
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--progress-stage", default="train", help="progress.py stage key (OCD_PROGRESS=dram project)")
    ap.add_argument("--progress-every", type=int, default=5)
    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--voxelizer", default=None,
                    help="(testing) python file providing voxelize_batch/extract_profile instead of ocdvox.dram_voxel")
    a = ap.parse_args(argv)

    os.chdir(ROOT)
    if a.voxelizer:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_dram_vox_override", a.voxelizer)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        dram_ml.set_voxelizer(mod)
        print(f"[voxelizer override] {a.voxelizer}")
    elif dram_ml._dv() is None:
        print("[warn] ocdvox.dram_voxel not importable: official extraction -> numpy quadrant recipe, no baseline voxels")
    prog = make_progress(a.progress_stage, a.progress_every, not a.no_progress)
    prog.call("run", 0.0, "DRAM ML 학습 시작 (데이터 로드)")
    try:
        model, log = dram_ml.train_all(
            db=a.db, vox=a.vox, out=a.out, epochs=a.epochs, device=a.device, time_budget=a.time_budget,
            log_path=None, max_n=a.max_n, progress=prog, final_eval=not a.no_final_eval,
            batch=a.batch, lr=a.lr, zdim=a.zdim, n_heads=a.heads, decoder=a.decoder, dec_rank=a.dec_rank,
            w_prof=a.w_prof, w_int=a.w_int, noise_level=a.noise_level, epochs_enc=a.epochs_enc,
            epochs_e2e=a.epochs_e2e, seed=a.seed, torch_threads=a.threads, eval_n=a.eval_n,
            monitor_every=a.monitor_every,
        )
        if not a.no_final_eval:
            t0 = time.time()
            m_cpu = dram_ml.DRAMModel.load(a.out, device="cpu") if a.out else model.cpu()
            log["ood"] = ood_report(m_cpu, a.db, a.eval_n, a.ood_edge)
            log["t_ood_s"] = time.time() - t0
    except Exception:
        prog.call("fail", 0.0, "DRAM ML 학습 실패 (로그 확인)")
        raise
    if a.log:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
        with open(a.log, "w") as f:
            json.dump(_jsonable(log), f, indent=1)
    fin = log.get("final", {})
    note = f"{log['t_total_s'] / 60:.1f} min"
    if "test" in fin and "direct" in fin["test"]:
        m = fin["test"]["direct"]["metrics"]
        note += f", test d_si 3σ {m['d_si'].get('s3', float('nan')):.2f} nm"
    prog.call("done", 1.0, note)
    names = list(dram_ml.REPORT_METRICS)
    for split, d in fin.items():
        print(f"== {split}")
        for mode in ("vox_floor", "ae_floor", "direct", "refined", "baseline"):
            if mode in d:
                print(f"[{split}/{mode} vs fine true_metrics]\n" + dram_ml.format_metric_table(d[mode], names))
    for part in ("edge", "core"):
        if part in log.get("ood", {}):
            print(f"[test/OOD {part} n={log['ood'][f'n_{part}']}]\n" + dram_ml.format_metric_table(log["ood"][part], names))
    print(f"log -> {a.log}; model -> {a.out}")


if __name__ == "__main__":
    main()
