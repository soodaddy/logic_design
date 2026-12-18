"""Self-checks of ocdvox/dram_sdf.py (SDF-Voxel, SPEC D4) -> results/dram/hfin/sdf_checks.json.

(a) continuity of h_fin +-0.2 nm in 0.02 nm steps: ramp vs threshold (sub-samples) vs threshold (voxel centre)
    vs dram_voxel.voxelize, measured on frac and on the RCWA spectrum (sigma units)
(b) H_fin / D_act / D_sti extraction accuracy on >= 50 random structures (SDF level set, voxel level set, window,
    and dram_voxel.extract_profile -> dram_metrics)
(c) spectrum equivalence sdf_to_frac vs voxelize (and simulate_exact) on 8 structures
(d) SDF accuracy against a numerical EDT (0.1 nm mask from dram_geometry.material_at), plus edge cases
Usage: OMP_NUM_THREADS=1 .venv/bin/python scripts/check_dram_sdf.py [--workers 8] [--n 60]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from ocdvox import dram_geometry as D  # noqa: E402
from ocdvox import dram_sdf as S  # noqa: E402
from ocdvox import dram_spectra as SP  # noqa: E402
from ocdvox import dram_voxel as V  # noqa: E402
from ocdvox import recipe  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "dram", "hfin", "sdf_checks.json")
IH = D.P_IDX["h_fin"]


def make_frac(p, method):
    if method == "voxelize":
        return V.voxelize(p)
    return S.sdf_to_frac(p, mode=method)


def _spec_job(args):
    kind, p, method = args
    t0 = time.process_time()
    if kind == "exact":
        s = SP.simulate_exact(p)
    else:
        s = SP.simulate_spectrum(make_frac(p, method))
    return s, time.process_time() - t0


def _frac_job(args):
    p, method = args
    return make_frac(p, method)


def _extract_job(p):
    t0 = time.process_time()
    fv = V.voxelize(p)
    fs = S.sdf_to_frac(p)
    r = dict(
        sdf_root=S.hfin_from_sdf(p, "root"),
        sdf_grid=S.hfin_from_sdf(p, "grid"),
        vox_ls=S.hfin_from_frac(fv, extrap=True),
        vox_win=S.hfin_from_frac(fv, extrap=False),
        sdfvox_ls=S.hfin_from_frac(fs, extrap=True),
        metrics=V.extract_metrics(fv),
        true_metrics=D.true_metrics(p),
    )
    # CD(z) accuracy: SDF level set vs analytic, voxel slice-mean vs analytic slice mean
    rr = r["sdf_root"]
    cd_err = []
    for key, reg in (("cd_aa", "aa"), ("cd_sti", "sti")):
        ok = np.isfinite(rr[key])
        cd_err.append(np.abs(rr[key][ok] - D.trench_cd(p, rr["z_cd"][ok], reg)).max())
    hv = r["vox_ls"]
    e = D.z_edges()
    cdv_err = []
    for key, reg in (("cd_aa", "aa"), ("cd_sti", "sti")):
        ok = np.flatnonzero(np.isfinite(hv[key]) & (e[1:] > -D.derived(p)["d_si" if reg == "aa" else "d_sti"] + 0.0)
                            & (e[:-1] <= 0.0))
        errs = []
        for k in ok:
            zz = np.linspace(e[k], e[k + 1], 401)[1:-1]
            errs.append(abs(hv[key][k] - D.trench_cd(p, zz, reg).mean()))
        cdv_err.append(max(errs) if errs else np.nan)
    r["cd_sdf_maxerr"] = cd_err
    r["cd_vox_maxerr"] = cdv_err
    r["t"] = time.process_time() - t0
    return r


# --------------------------------------------------------------------------- (a) continuity
def check_continuity(pool, bases, n_half=10, step=0.02):
    print("=== (a) continuity: h_fin +-0.2 nm, 0.02 nm steps ===")
    methods = ("ramp", "threshold", "center", "voxelize")
    out = {}
    for bname, p0 in bases.items():
        hs = p0[IH] + step * (np.arange(2 * n_half + 1) - n_half)
        P = [np.r_[p0[:IH], h, p0[IH + 1:]] for h in hs]
        jobs = [("frac", p, m) for m in methods for p in P]
        specs = list(pool.map(_spec_job, jobs))
        fr = list(pool.map(_frac_job, [(p, m) for m in methods for p in P]))
        res = {}
        n = len(P)
        for j, m in enumerate(methods):
            Ss = np.array([s for s, _ in specs[j * n:(j + 1) * n]])
            F = np.array(fr[j * n:(j + 1) * n], dtype=np.float64)
            sig = SP.noise_sigma(Ss[n_half])
            dS = np.diff(Ss, axis=0) / sig                         # (n-1, 5, W)
            nrm = np.sqrt((dS ** 2).sum((1, 2)))
            mean = dS.mean(0)
            jitter = float(np.sqrt(((dS - mean) ** 2).sum((1, 2)).mean()) / np.sqrt((mean ** 2).sum()) * 100)
            dF = np.abs(np.diff(F, axis=0)).max(axis=(1, 2, 3, 4))
            zero_frac = float(np.mean(dF == 0.0))
            zero_spec = float(np.mean(nrm <= 1e-9 * max(nrm.max(), 1e-30)))
            # oxide volume derivative (nm^3 per nm of h_fin) per step
            vol = F[..., D.SIO2].sum((1, 2, 3)) * D.DXV * D.DYV * D.DZ
            dv = np.diff(vol) / step
            hf = np.array([S.hfin_from_frac(f)["h_fin"] for f in F])
            dh = np.diff(hf) / step
            res[m] = dict(
                jitter_pct=jitter, step_norm_sigma_median=float(np.median(nrm)),
                step_norm_max_over_min=float(nrm.max() / max(nrm.min(), 1e-30)),
                zero_step_frac_fraction=zero_frac, zero_step_spec_fraction=zero_spec,
                grad_norm_sigma_per_nm=float(np.sqrt((mean ** 2).sum()) / step),
                dVox_dh_mean=float(dv.mean()), dVox_dh_rel_std=float(dv.std() / max(abs(dv.mean()), 1e-30)),
                dHfin_extracted_dh_mean=float(dh.mean()), dHfin_extracted_dh_std=float(dh.std()),
                n_layers=int(SP.n_optical_layers(F[n_half])),
            )
            res[m]["_mean_dS"] = mean
        g_ref = res["voxelize"].pop("_mean_dS")
        for m in methods[:-1]:
            g = res[m].pop("_mean_dS")
            res[m]["grad_cos_vs_voxelize"] = float((g * g_ref).sum() / np.sqrt((g ** 2).sum() * (g_ref ** 2).sum()))
            res[m]["grad_ratio_vs_voxelize"] = float(np.sqrt((g ** 2).sum() / (g_ref ** 2).sum()))
        out[bname] = res
        for m, r in res.items():
            print(f"  {bname:8s} {m:9s}: jitter {r['jitter_pct']:8.2f} %  zero steps frac {r['zero_step_frac_fraction']:.2f}"
                  f" spec {r['zero_step_spec_fraction']:.2f}  |dS| median {r['step_norm_sigma_median']:.3f} sigma/step"
                  f" max/min {r['step_norm_max_over_min']:.2f}  dV/dh rel-std {r['dVox_dh_rel_std']:.3f}"
                  f"  dHfin/dh {r['dHfin_extracted_dh_mean']:.3f}+-{r['dHfin_extracted_dh_std']:.3f}"
                  + (f"  cos {r.get('grad_cos_vs_voxelize', 1):.4f} ratio {r.get('grad_ratio_vs_voxelize', 1):.3f}"))
    return out


# --------------------------------------------------------------------------- (b) extraction
def check_extraction(pool, n, seed=20261219):
    print(f"=== (b) extraction accuracy, {n} random structures ===")
    rng = np.random.default_rng(seed)
    P = D.sample_params(rng, n)
    t0 = time.time()
    R = list(pool.map(_extract_job, list(P)))
    print(f"  {time.time() - t0:.0f} s wall, CPU/structure {np.median([r['t'] for r in R]):.2f} s")
    truth_pt = dict(d_act=P[:, D.P_IDX["d_si"]], d_sti=P[:, D.P_IDX["d_si"]] + P[:, IH], h_fin=P[:, IH])
    truth_win = dict(d_act=np.array([r["true_metrics"]["d_si"] for r in R]),
                     d_sti=np.array([r["true_metrics"]["d_sti"] for r in R]),
                     h_fin=np.array([r["true_metrics"]["h_fin"] for r in R]))
    getters = {
        "sdf_levelset_root": lambda r, k: r["sdf_root"][k],
        "sdf_levelset_grid5nm": lambda r, k: r["sdf_grid"][k],
        "voxel_levelset(hfin_from_frac)": lambda r, k: r["vox_ls"][k],
        "voxel_levelset_no_extrap": lambda r, k: r["vox_win"][k],
        "voxel_window(hfin_from_frac *_win)": lambda r, k: r["vox_ls"][k + "_win"],
        "dram_voxel.extract_profile->dram_metrics": lambda r, k: r["metrics"][{"d_act": "d_si", "d_sti": "d_sti", "h_fin": "h_fin"}[k]],
        "sdf_to_frac + hfin_from_frac": lambda r, k: r["sdfvox_ls"][k],
    }
    out = {"n": n, "seed": seed, "vs_param_point": {}, "vs_true_metrics_window": {}}
    for tname, T in (("vs_param_point", truth_pt), ("vs_true_metrics_window", truth_win)):
        print(f"  -- truth: {tname}")
        for g, fn in getters.items():
            row = {}
            for k in ("d_act", "d_sti", "h_fin"):
                e = np.array([fn(r, k) for r in R], dtype=np.float64) - T[k]
                row[k] = dict(rmse=float(np.sqrt(np.mean(e ** 2))), max=float(np.abs(e).max()), bias=float(e.mean()))
            out[tname][g] = row
            print(f"    {g:44s} " + "  ".join(f"{k} rmse {v['rmse']:.4f} max {v['max']:.4f} bias {v['bias']:+.4f}"
                                              for k, v in row.items()))
    cd_s = np.array([r["cd_sdf_maxerr"] for r in R]); cd_v = np.array([r["cd_vox_maxerr"] for r in R])
    out["cd_sdf_levelset_maxerr_nm"] = dict(aa=float(np.nanmax(cd_s[:, 0])), sti=float(np.nanmax(cd_s[:, 1])))
    out["cd_voxel_slice_mean_maxerr_nm"] = dict(aa=float(np.nanmax(cd_v[:, 0])), sti=float(np.nanmax(cd_v[:, 1])),
                                               aa_median=float(np.nanmedian(cd_v[:, 0])), sti_median=float(np.nanmedian(cd_v[:, 1])))
    print(f"  CD(z) SDF level set max err {out['cd_sdf_levelset_maxerr_nm']}, voxel slice-mean {out['cd_voxel_slice_mean_maxerr_nm']}")
    out["rnd_range"] = [float(P[:, 7].min()), float(P[:, 7].max())]
    return out


# --------------------------------------------------------------------------- (c) spectra
def check_spectra(pool, n=8, seed=7):
    print(f"=== (c) spectrum equivalence, {n} structures ===")
    rng = np.random.default_rng(seed)
    P = np.vstack([D.NOMINAL[None], D.sample_params(rng, n - 1)])
    jobs = [(k, p, m) for p in P for (k, m) in (("frac", "voxelize"), ("frac", "ramp"), ("exact", None))]
    res = list(pool.map(_spec_job, jobs))
    fr = list(pool.map(_frac_job, [(p, m) for p in P for m in ("voxelize", "ramp")]))
    rows = []
    for i, p in enumerate(P):
        Sv, Sr, Se = (res[3 * i + j][0] for j in range(3))
        sig = SP.noise_sigma(Sv)
        W = recipe.Whitener(Sv)
        fv, fs = fr[2 * i], fr[2 * i + 1]
        r = dict(
            ramp_vs_voxelize_max_sigma=float(np.abs(Sr - Sv).max() / 1.0 if False else (np.abs(Sr - Sv) / sig).max()),
            ramp_vs_voxelize_median_sigma=float(np.median(np.abs(Sr - Sv) / sig)),
            ramp_vs_voxelize_chi2_white=float(np.mean(W(Sr - Sv) ** 2)),
            voxelize_vs_exact_max_sigma=float((np.abs(Sv - Se) / sig).max()),
            ramp_vs_exact_max_sigma=float((np.abs(Sr - Se) / sig).max()),
            frac_maxdiff=float(np.abs(fs - fv).max()), frac_meandiff=float(np.abs(fs - fv).mean()),
            vol_diff_nm3=((fs.astype(np.float64) - fv).sum((0, 1, 2)) * D.DXV * D.DYV * D.DZ).round(3).tolist(),
            layers_voxelize=int(SP.n_optical_layers(fv)), layers_ramp=int(SP.n_optical_layers(fs)),
            ch_max_sigma=dict(zip(SP.CHANNELS, (np.abs(Sr - Sv) / sig).max(1).round(4).tolist())),
        )
        rows.append(r)
        print(f"  #{i}: ramp vs voxelize max {r['ramp_vs_voxelize_max_sigma']:.3f} sigma median {r['ramp_vs_voxelize_median_sigma']:.4f}"
              f" chi2w {r['ramp_vs_voxelize_chi2_white']:.4f} | voxelize vs exact {r['voxelize_vs_exact_max_sigma']:.3f}"
              f" ramp vs exact {r['ramp_vs_exact_max_sigma']:.3f} | frac max {r['frac_maxdiff']:.4f} mean {r['frac_meandiff']:.1e}"
              f" vol {r['vol_diff_nm3']} L {r['layers_voxelize']}/{r['layers_ramp']}")
    mx = np.array([r["ramp_vs_voxelize_max_sigma"] for r in rows])
    summ = dict(worst_max_sigma=float(mx.max()), median_max_sigma=float(np.median(mx)),
                median_point_sigma=float(np.median([r["ramp_vs_voxelize_median_sigma"] for r in rows])),
                voxelize_vs_exact_worst=float(max(r["voxelize_vs_exact_max_sigma"] for r in rows)),
                ramp_vs_exact_worst=float(max(r["ramp_vs_exact_max_sigma"] for r in rows)))
    print(f"  summary {summ}")
    return dict(per_structure=rows, summary=summ, params=P.tolist())


# --------------------------------------------------------------------------- (d) SDF accuracy + edge cases
def _edt_check(p, h=0.1):
    """phi vs EDT of a 0.1 nm mask (dram_geometry.material_at) in a box around the saddle fin / trench bottoms."""
    d = D.derived(p)
    x = np.arange(0.5 * D.PX - 0.0, 0.5 * D.PX + 14.0, h) + 0.5 * h          # X in [0, 14]
    y = np.arange(0.5 * D.PY - 0.0, D.PY, h) + 0.5 * h                        # Y in [0, 16] (AA centre -> STI centre)
    z = np.arange(-d["d_sti"] - 4.0, -d["d_si"] + 8.0, h)[::-1]
    out = {}
    Z3, Y3, X3 = np.meshgrid(z, y, x, indexing="ij")
    M = D.material_at(p, X3, Y3, Z3)
    # test points: random in the box, away from the non-mirror box faces by 1.5 nm
    rng = np.random.default_rng(0)
    for m in (D.SI, D.SIO2, D.AIR):
        mask = M == m
        din = ndimage.distance_transform_edt(mask, sampling=h)
        dout = ndimage.distance_transform_edt(~mask, sampling=h)
        ref = np.where(mask, -(din - 0.5 * h), dout - 0.5 * h)
        k = rng.integers(0, [z.size, y.size, x.size], size=(60000, 3))
        k = k[(x[k[:, 2]] < x[-1] - 1.5) & (z[k[:, 0]] < z[0] - 1.5) & (z[k[:, 0]] > z[-1] + 1.5)]
        pts = (x[k[:, 2]], y[k[:, 1]], z[k[:, 0]])
        ph = S.sdf(p, *pts, material=int(m))
        r = ref[k[:, 0], k[:, 1], k[:, 2]]
        near = np.abs(r) < 1.0
        sign_ok = np.mean(np.sign(ph[np.abs(r) > h]) == np.sign(r[np.abs(r) > h]))
        out[D.MATERIALS[m]] = dict(n_near=int(near.sum()), near_abs_err_median=float(np.median(np.abs(ph - r)[near])),
                                   near_abs_err_p99=float(np.quantile(np.abs(ph - r)[near], 0.99)),
                                   near_abs_err_max=float(np.abs(ph - r)[near].max()), sign_agreement=float(sign_ok),
                                   edt_resolution_nm=h)
    return out


def check_sdf_and_edges():
    print("=== (d) SDF vs EDT (0.1 nm mask) and edge cases ===")
    res = {}
    t0 = time.time()
    for name, p in (("nominal", D.NOMINAL), ("rnd0.05", np.r_[D.NOMINAL[:7], 0.05, D.NOMINAL[8:]])):
        res[name] = _edt_check(p)
        print(f"  EDT {name}: " + "; ".join(f"{k}: med {v['near_abs_err_median']:.3f} p99 {v['near_abs_err_p99']:.3f}"
                                            f" max {v['near_abs_err_max']:.3f} sign {v['sign_agreement']:.4f}" for k, v in res[name].items()))
    print(f"  ({time.time() - t0:.0f} s)")
    edges = {}
    base = D.NOMINAL.copy()
    cases = {"classic(rnd=bow=dcd=0)": dict(rnd=0.0, bow=0.0, dcd_sti=0.0), "rnd_max": dict(rnd=1.2),
             "bow_max": dict(bow=2.5), "neck": dict(bow=-1.0), "h_fin_min": dict(h_fin=15.0), "h_fin_max": dict(h_fin=45.0),
             "swa90": dict(swa=90.0), "aa_tap0": dict(aa_tap=0.0), "dcd_sti_min": dict(dcd_sti=-1.0)}
    for cname, ch in cases.items():
        p = base.copy()
        for k, v in ch.items():
            p[D.P_IDX[k]] = v
        try:
            D.validate_params(p)
        except ValueError as e:
            edges[cname] = dict(error=str(e)); continue
        t1 = time.time(); fs = S.sdf_to_frac(p); dt = time.time() - t1
        fv = V.voxelize(p)
        hs = S.hfin_from_sdf(p); hf = S.hfin_from_frac(fv)
        edges[cname] = dict(sum_err=float(np.abs(fs.sum(-1) - 1).max()), min=float(fs.min()),
                            sym_x=float(np.abs(fs - fs[:, :, ::-1]).max()), sym_y=float(np.abs(fs - fs[:, ::-1]).max()),
                            frac_maxdiff_vs_voxelize=float(np.abs(fs - fv).max()),
                            hfin_sdf_err=float(hs["h_fin"] - p[IH]), hfin_vox_ls_err=float(hf["h_fin"] - p[IH]),
                            hfin_vox_win_err=float(hf["h_fin_win"] - p[IH]), t_sdf_to_frac_s=dt)
        print(f"  {cname:24s} {edges[cname]}")
    res["edge_cases"] = edges
    # timing
    t1 = time.process_time(); S.sdf_to_frac(D.NOMINAL); t_r = time.process_time() - t1
    t1 = time.process_time(); S.hfin_from_frac(V.voxelize(D.NOMINAL)); t_h = time.process_time() - t1
    t1 = time.process_time(); S.cross_sections(D.NOMINAL); t_c = time.process_time() - t1
    res["timing_cpu_s"] = dict(sdf_to_frac=t_r, hfin_from_frac_incl_voxelize=t_h, cross_sections=t_c)
    print(f"  timing {res['timing_cpu_s']}")
    return res


# --------------------------------------------------------------------------- (e) voxel noise
def _noise_job(args):
    p, sig, seed = args
    rng = np.random.default_rng(seed)
    f = V.voxelize(p).astype(np.float64)
    fn = V.clean_frac(f + sig * rng.standard_normal(f.shape))
    h = S.hfin_from_frac(fn)
    m = V.extract_metrics(fn)
    return h["h_fin"] - p[IH], h["h_fin_win"] - p[IH], m["h_fin"] - p[IH], h["d_act"] - p[8], m["d_si"] - p[8]


def check_noise(pool, n=20, reps=3):
    print("=== (e) i.i.d. voxel noise + clean_frac: H_fin extraction ===")
    P = D.sample_params(np.random.default_rng(11), n)
    out = {}
    for sig in (0.01, 0.03, 0.05, 0.1):
        R = np.array(list(pool.map(_noise_job, [(p, sig, 1000 * i + r) for i, p in enumerate(P) for r in range(reps)])))
        rm = np.sqrt((R ** 2).mean(0))
        out[str(sig)] = dict(h_fin_levelset_rmse=rm[0], h_fin_window_rmse=rm[1], h_fin_dram_metrics_rmse=rm[2],
                             d_act_levelset_rmse=rm[3], d_act_dram_metrics_rmse=rm[4], n=int(R.shape[0]))
        print(f"  sigma {sig}: H_fin rmse level set {rm[0]:.3f} | window {rm[1]:.3f} | dram_metrics {rm[2]:.3f}"
              f"   D_act level set {rm[3]:.3f} | dram_metrics {rm[4]:.3f} nm")
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--only", default="abcde")
    a = ap.parse_args()
    T0 = time.time()
    out = dict(module="ocdvox/dram_sdf.py", ns=list(S.NS_DEFAULT), n_straight=S.N_STRAIGHT, n_round=S.N_ROUND)
    if os.path.exists(OUT):
        try:
            out.update({k: v for k, v in json.load(open(OUT)).items() if k in ("continuity", "extraction", "spectra", "sdf", "noise")})
        except Exception:
            pass
    classic = D.NOMINAL.copy()
    classic[[5, 7, 10]] = 0.0
    with ProcessPoolExecutor(a.workers) as pool:
        if "d" in a.only:
            out["sdf"] = check_sdf_and_edges()
        if "b" in a.only:
            out["extraction"] = check_extraction(pool, a.n)
        if "a" in a.only:
            out["continuity"] = check_continuity(pool, {"nominal": D.NOMINAL, "classic": classic})
        if "c" in a.only:
            out["spectra"] = check_spectra(pool)
        if "e" in a.only:
            out["noise"] = check_noise(pool)
    out["wall_s"] = time.time() - T0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(_jsonable(out), fh, indent=1, ensure_ascii=False)
    print(f"wrote {OUT} ({out['wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
