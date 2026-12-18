"""Structure-generic Voxel-OCD recipe (SPEC v3.0 D2, owner: OCD metrology expert, ML expert consulted).

One entry point for the five recipe algorithms compared in GAA (SPEC G7) and DRAM (SPEC D3), on any structure
that has an adapter.  NOTHING algorithmic is re-implemented here: the adapters bind the existing structure modules
(geometry / voxel / spectra / recipe / ml) and every algorithm calls their functions -
gaa_recipe.refine / ClassicLibrary.fit / project_to_params / init_from_profile (DRAM: the same engine bound with
ops = dram_recipe), gaa_ml.GAAModel.predict / dram_ml.DRAMModel.predict, <structure>_voxel.voxelize /
extract_profile, and <structure>_spectra.simulate_*.  Same settings -> the same numbers as the evaluation scripts
(scripts/gaa_04_refine.py, dram_04_refine.py; checked in reports/dram_metrology_expert.md, "알고리즘 선별").

Algorithms (strategy objects in ALGORITHMS)
-------------------------------------------
    classic  classic OCD: reduced shape-model library (CLASSIC_FREE; GAA 11, DRAM 9 parameters, the rest fixed
             at 0 / NOMINAL) nearest neighbour + RCWA LM of the reduced parameters with diverse restarts
    ml       voxel-ML alone: spectrum -> material voxel fractions (no RCWA online); metrics from
             extract_profile(frac); optional RCWA closure chi2 (closure=True)
    A        classic result -> RCWA LM over ALL generator parameters, Gaussian range prior
             (mu = mid-range, sigma = range / sqrt 12) = classic OCD with the extended shape model, no ML
    B        ML voxels -> projection onto the generator parameters (voxel L2, no RCWA; starts
             init_from_profile(extract_profile(frac)) and the ML parameter head) -> same LM + range prior
    P        ML prior hybrid: B's projection as start AND as the prior mean, sigma = ml_prior_frac x range
             (or a calibrated prior_sigma) - ML used as an informative prior
The default algorithm is a single constant (DEFAULT_ALGORITHM, per-structure overrides in STRUCTURE_DEFAULTS),
set from results/algorithm_selection.json (scripts/select_algorithm.py).

API
---
    run(structure, meas_spec, algorithm=None, **opts) -> RecipeResult
        opts: harmonics, max_nfev (full LM, default adapter.refine_max_nfev), start (skip the start stage:
        (NP,) parameters), ml_pred (precomputed model.predict dict for THIS spectrum), prior ("range" | "none"),
        ml_prior_frac / prior_sigma (P), classic_max_nfev / n_starts / max_retries / lib (classic),
        build_library (int: build the classic library with that many entries if missing), workers (library build),
        model_dir, torch_threads, closure (ml: RCWA closure chi2), level (noise level, 1.0)
    RecipeResult(structure, algorithm, params, metrics, profile, frac, chi2, chi2_init, nfev, nsim, time_s, start,
                 stages, settings).to_dict(include_frac=False) / .metric_errors(true_params)
    get_adapter(name) -> StructureAdapter ; ADAPTERS ; ALGORITHMS ; default_algorithm(structure)

CLI
---
    .venv/bin/python -m ocdvox.voxel_ocd_recipe --list
    .venv/bin/python -m ocdvox.voxel_ocd_recipe --structure dram --algo B --spec meas.npy [--row 0] [--out r.json]
    .venv/bin/python -m ocdvox.voxel_ocd_recipe --structure gaa --algo A --db data/gaa/db.npz --split test --row 23 \
        --noise-seed 2024 --truth          # DB spectrum + seeded instrument noise (as 03), metric errors vs truth
Spectra: (5, W) = spectra.CHANNELS x spectra.WAVELENGTHS (Rp, Rs at normal incidence; N, C, S at 65 deg).
Set OMP_NUM_THREADS=1 for multi-process use (the CLI does it before numpy is imported when run with -m).
"""
from __future__ import annotations

import os

if __name__ == "__main__":   # single-thread BLAS for the CLI (numpy may already be imported by ocdvox/__init__)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------------- selection (scripts/select_algorithm.py)
# Provisional (GAA only, DRAM pending): see results/algorithm_selection.json and reports/dram_metrology_expert.md.
DEFAULT_ALGORITHM = "B"
STRUCTURE_DEFAULTS: dict = {}          # e.g. {"dram": "A"} if the selection keeps structure-specific defaults
SELECTION_FILE = "results/algorithm_selection.json"


def default_algorithm(structure: str) -> str:
    return STRUCTURE_DEFAULTS.get(structure, DEFAULT_ALGORITHM)


# --------------------------------------------------------------------------- caches (library / model per path)
_CACHE: dict = {}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# =========================================================================== structure adapters
@dataclass
class StructureAdapter:
    """Binds one structure's modules + recipe settings.  Module attributes are imported lazily (torch / RCWA
    are only loaded when an algorithm needs them).  The recipe module must follow the gaa_recipe engine API
    (gaa_recipe itself, or a module that binds the engine with ops = itself, like dram_recipe)."""

    name: str
    description: str
    recipe_mod: str
    geometry_mod: str
    spectra_mod: str
    ml_mod: str
    ml_class: str
    model_dir: str
    classic_lib: str
    db: str
    results_dir: str
    classic_opts: dict = field(default_factory=lambda: dict(max_nfev=8, n_starts=1, max_retries=2))
    refine_max_nfev: int = 8
    ml_prior_frac: float = 0.1
    labels: dict = field(default_factory=dict)       # algorithm -> method label in <results_dir>/refine.json
    predicted_kw: dict = field(default_factory=dict)  # extra kwargs of simulate_spectrum for ML voxels

    # ---- modules
    @property
    def R(self):
        return importlib.import_module(self.recipe_mod)

    @property
    def G(self):
        return importlib.import_module(self.geometry_mod)

    @property
    def gs(self):
        return importlib.import_module(self.spectra_mod)

    @property
    def gv(self):
        return self.R._gv()

    # ---- structure constants
    @property
    def param_names(self):
        return tuple(self.R.PARAM_NAMES)

    @property
    def n_params(self) -> int:
        return int(self.R.NP)

    @property
    def classic_free(self):
        return tuple(self.R.CLASSIC_FREE)

    @property
    def metric_names(self):
        return tuple(self.R.METRIC_NAMES)

    @property
    def control_limits(self) -> dict:
        return dict(self.R.CONTROL_LIMITS)          # = L0

    def metric_group(self, k: str) -> str:
        return self.R.metric_group(k)

    def range_prior(self):
        """Generator range as a Gaussian prior: mu = mid-range, sigma = range / sqrt(12) (SPEC G7 / D3)."""
        R = self.R
        if hasattr(R, "range_prior"):
            return R.range_prior()
        return 0.5 * (R.LO + R.HI), R.RANGE / np.sqrt(12.0)

    # ---- geometry / optics hooks
    def make_feasible(self, p):
        return self.R.make_feasible(np.asarray(p, np.float64))

    def voxelize(self, p):
        return self.gv.voxelize(np.asarray(p, np.float64))

    def extract_profile(self, frac):
        return self.gv.extract_profile(np.asarray(frac))

    def metrics_of_frac(self, frac) -> dict:
        return self.R.metrics_of_frac(frac)

    def metrics_of_params(self, p) -> dict:
        return self.R.metrics_of_params(np.asarray(p, np.float64))

    def simulate_params(self, p, harmonics=None):
        return self.gs.simulate_params(np.asarray(p, np.float64), harmonics=harmonics)

    def simulate_frac(self, frac, harmonics=None, predicted: bool = True):
        kw = dict(self.predicted_kw) if predicted else {}
        return self.gs.simulate_spectrum(np.asarray(frac), harmonics=harmonics, **kw)

    def gof(self, meas, sim, level: float = 1.0) -> dict:
        return self.R.gof(np.asarray(meas, np.float64), np.asarray(sim, np.float64), level)

    # ---- recipe hooks
    def refine(self, meas, p0, free_idx, prior_mu=None, prior_sigma=None, level=1.0, max_nfev=8, harmonics=None):
        return self.R.refine(np.asarray(meas, np.float64), np.asarray(p0, np.float64), list(free_idx),
                             prior_mu=prior_mu, prior_sigma=prior_sigma, level=level, max_nfev=max_nfev,
                             harmonics=harmonics)

    def classic_library(self, path=None, build: int = 0, workers: int = 1, harmonics=None, seed: int = 11):
        path = path or self.classic_lib
        key = ("lib", self.name, os.path.abspath(path))
        if key not in _CACHE:
            lib = self.R.ClassicLibrary(path)
            if os.path.exists(path):
                lib.load()
            elif build:
                lib.build(int(build), seed=seed, workers=workers, harmonics=harmonics, force=True)
            else:
                raise FileNotFoundError(f"{self.name}: classic library {path} not found (build it with the 03 "
                                        f"evaluation script or pass build_library=<n>)")
            _CACHE[key] = lib
        return _CACHE[key]

    def classic_fit(self, meas, lib, level=1.0, max_nfev=8, n_starts=1, max_retries=2, harmonics=None):
        return lib.fit(np.asarray(meas, np.float64), level=level, max_nfev=max_nfev, n_starts=n_starts,
                       harmonics=harmonics, max_retries=max_retries)

    def load_model(self, model_dir=None, torch_threads: int = 1):
        model_dir = model_dir or self.model_dir
        key = ("model", self.name, os.path.abspath(model_dir))
        if key not in _CACHE:
            if not os.path.isdir(model_dir):
                raise FileNotFoundError(f"{self.name}: ML model directory {model_dir} not found")
            import torch
            torch.set_num_threads(max(1, int(torch_threads)))
            cls = getattr(importlib.import_module(self.ml_mod), self.ml_class)
            _CACHE[key] = cls.load(model_dir, device="cpu")
        return _CACHE[key]

    def ml_predict(self, meas, model_dir=None, torch_threads: int = 1) -> dict:
        """model.predict(spectrum) -> dict(frac (NZ,NY,NX,M) cleaned, frac_std, params_hat (NP,))."""
        model = self.load_model(model_dir, torch_threads)
        r = model.predict(np.asarray(meas, np.float64)[None])
        return {k: v[0] for k, v in r.items() if isinstance(v, np.ndarray) and v.ndim >= 1}

    def projection_starts(self, frac, params_hat):
        return [self.R.init_from_profile(self.extract_profile(frac)), self.make_feasible(params_hat)]

    def project(self, frac, params_hat) -> dict:
        frac = np.asarray(frac, np.float32)
        return self.R.project_to_params(frac, starts=self.projection_starts(frac, params_hat))


class ContactHoleAdapter(StructureAdapter):
    """Contact hole (SPEC v1, ocdvox.recipe / voxel / spectra / ml).  Its recipe module predates the ops engine
    (no feasibility repair, no metric table / control limits) -> 'metrics' are the scalar features of
    voxel.extract_profile (t_mask, t_ox, d_rec, top_z); CD(z) is in 'profile'."""

    @property
    def gv(self):
        return importlib.import_module("ocdvox.voxel")

    @property
    def n_params(self) -> int:
        return len(self.R.PARAM_NAMES)

    @property
    def metric_names(self):
        return ("t_mask", "t_ox", "d_rec", "top_z")

    @property
    def control_limits(self) -> dict:
        return {}

    def metric_group(self, k):
        return "-"

    def make_feasible(self, p):
        return np.clip(np.asarray(p, np.float64), self.R.LO, self.R.HI)

    def extract_profile(self, frac):
        from ocdvox import ml
        return ml.extract_profile_pred(np.asarray(frac))

    def metrics_of_frac(self, frac) -> dict:
        pr = self.extract_profile(frac)
        return {k: float(pr[k]) for k in self.metric_names}

    def metrics_of_params(self, p) -> dict:
        pr = self.gv.extract_profile(self.voxelize(p))
        return {k: float(pr[k]) for k in self.metric_names}

    def simulate_params(self, p, harmonics=None):
        return self.R._sim(np.asarray(p, np.float64), harmonics=tuple(harmonics or (2, 2)))

    def simulate_frac(self, frac, harmonics=None, predicted=True):
        return self.gs.simulate_spectrum(np.asarray(frac), harmonics=tuple(harmonics or (2, 2)))

    def gof(self, meas, sim, level=1.0):
        return self.R.gof(np.asarray(meas, np.float64), np.asarray(sim, np.float64), level)

    def refine(self, meas, p0, free_idx, prior_mu=None, prior_sigma=None, level=1.0, max_nfev=8, harmonics=None):
        return self.R.refine(np.asarray(meas, np.float64), np.asarray(p0, np.float64), list(free_idx), level=level,
                             max_nfev=max_nfev, harmonics=tuple(harmonics or (2, 2)), prior_mu=prior_mu,
                             prior_sigma=prior_sigma)

    def classic_fit(self, meas, lib, level=1.0, max_nfev=8, n_starts=1, max_retries=2, harmonics=None):
        return lib.fit(np.asarray(meas, np.float64), level=level, max_nfev=max_nfev, n_starts=n_starts,
                       harmonics=tuple(harmonics or (2, 2)), max_retries=max_retries)

    def ml_predict(self, meas, model_dir=None, torch_threads: int = 1) -> dict:
        model_dir = model_dir or self.model_dir
        key = ("model", self.name, os.path.abspath(model_dir))
        if key not in _CACHE:
            import torch
            torch.set_num_threads(max(1, int(torch_threads)))
            from ocdvox import ml
            _CACHE[key] = ml.VoxelOCDModel.load(model_dir, device="cpu")
        r = _CACHE[key].predict(np.asarray(meas, np.float64)[None])
        return {k: v[0] for k, v in r.items() if isinstance(v, np.ndarray) and v.ndim >= 1}

    def projection_starts(self, frac, params_hat):
        return [self.R.init_from_profile(self.extract_profile(frac)),
                np.clip(np.asarray(params_hat, np.float64), self.R.LO, self.R.HI)]


ADAPTERS = {
    "gaa": StructureAdapter(
        name="gaa", description="logic GAA nanosheet gate after channel release (SPEC v2, 15 params, CLASSIC_FREE 11)",
        recipe_mod="ocdvox.gaa_recipe", geometry_mod="ocdvox.gaa_geometry", spectra_mod="ocdvox.gaa_spectra",
        ml_mod="ocdvox.gaa_ml", ml_class="GAAModel", model_dir="models/gaa/", classic_lib="data/gaa/classic_lib.npz",
        db="data/gaa/db.npz", results_dir="results/gaa/",
        classic_opts=dict(max_nfev=6, n_starts=1, max_retries=1),         # results/gaa/classic_vs_ml.json settings
        refine_max_nfev=4,                                                 # SPEC G7 (results/gaa/refine.json)
        labels=dict(classic="classic11", ml="ml_voxel", A="classic_to_15", B="ml_to_15", P="ml_prior_15",
                    B_start="ml_start")),
    "dram": StructureAdapter(
        name="dram", description="DRAM BCAT WL trench after etch (SPEC v3, 13 params, CLASSIC_FREE 9)",
        recipe_mod="ocdvox.dram_recipe", geometry_mod="ocdvox.dram_geometry", spectra_mod="ocdvox.dram_spectra",
        ml_mod="ocdvox.dram_ml", ml_class="DRAMModel", model_dir="models/dram/",
        classic_lib="data/dram/classic_lib.npz", db="data/dram/db.npz", results_dir="results/dram/",
        classic_opts=dict(max_nfev=8, n_starts=1, max_retries=2),         # scripts/dram_03_evaluate.py defaults
        refine_max_nfev=8,                                                 # scripts/dram_04_refine.py default
        labels=dict(classic="classic9", ml="ml_voxel", A="classic_to_13", B="ml_to_13", P="ml_prior_13",
                    B_start="ml_start"),
        predicted_kw=dict(predicted=True)),                                # ML voxels: ref_eps = 0.04 (SPEC D3)
    "contact": ContactHoleAdapter(
        name="contact", description="3D contact-hole array (SPEC v1, 13 params, CLASSIC_FREE 7) - legacy API",
        recipe_mod="ocdvox.recipe", geometry_mod="ocdvox.voxel", spectra_mod="ocdvox.spectra",
        ml_mod="ocdvox.ml", ml_class="VoxelOCDModel", model_dir="models/", classic_lib="data/classic_lib.npz",
        db="data/db.npz", results_dir="results/",
        classic_opts=dict(max_nfev=8, n_starts=1, max_retries=2), refine_max_nfev=8,
        labels=dict(classic="classic", ml="ml", A="classic_to_13", B="ml_to_13", P="hybrid")),
}


def get_adapter(structure) -> StructureAdapter:
    if isinstance(structure, StructureAdapter):
        return structure
    try:
        return ADAPTERS[str(structure).lower()]
    except KeyError:
        raise KeyError(f"unknown structure {structure!r}; known: {sorted(ADAPTERS)}") from None


# =========================================================================== result
@dataclass
class RecipeResult:
    structure: str
    algorithm: str
    params: np.ndarray | None
    metrics: dict
    profile: dict
    frac: np.ndarray | None
    chi2: float | None
    chi2_init: float | None = None
    nfev: int | None = None
    nsim: int = 0                                 # RCWA solves online (all stages)
    time_s: float = 0.0
    start: np.ndarray | None = None
    stages: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    param_names: tuple = ()

    def params_dict(self) -> dict | None:
        return None if self.params is None else dict(zip(self.param_names, map(float, self.params)))

    def metric_errors(self, true_params) -> dict:
        """pred - truth per metric, truth = metrics of extract_profile(voxelize(true_params)) (SPEC G1 / D1)."""
        ad = get_adapter(self.structure)
        mt = ad.metrics_of_params(true_params)
        return {k: float(self.metrics.get(k, np.nan)) - float(mt.get(k, np.nan)) for k in ad.metric_names}

    def to_dict(self, include_frac: bool = False, include_profile: bool = True) -> dict:
        d = dict(structure=self.structure, algorithm=self.algorithm, params=self.params_dict(),
                 metrics=self.metrics, chi2=self.chi2, chi2_init=self.chi2_init, nfev=self.nfev, nsim=self.nsim,
                 time_s=self.time_s, start=None if self.start is None else dict(zip(self.param_names, self.start)),
                 stages=self.stages, settings=self.settings)
        if include_profile:
            d["profile"] = self.profile
        if include_frac and self.frac is not None:
            d["frac"] = self.frac
        return _jsonable(d)


# =========================================================================== algorithms
@dataclass
class Context:
    """Resolved options of one run."""
    level: float = 1.0
    harmonics: tuple | None = None
    max_nfev: int | None = None
    prior: str = "range"
    start: np.ndarray | None = None
    ml_pred: dict | None = None
    ml_prior_frac: float | None = None
    prior_sigma: np.ndarray | None = None
    classic_max_nfev: int | None = None
    n_starts: int | None = None
    max_retries: int | None = None
    lib: str | None = None
    build_library: int = 0
    workers: int = 1
    model_dir: str | None = None
    torch_threads: int = 1
    closure: bool = False
    keep_frac: bool = True


def _context(ad: StructureAdapter, opts: dict) -> Context:
    known = set(Context.__dataclass_fields__)
    bad = set(opts) - known
    if bad:
        raise TypeError(f"unknown option(s) {sorted(bad)}; allowed: {sorted(known)}")
    c = Context(**opts)
    if c.harmonics is not None:
        c.harmonics = tuple(int(v) for v in c.harmonics)
    c.max_nfev = ad.refine_max_nfev if c.max_nfev is None else int(c.max_nfev)
    c.classic_max_nfev = ad.classic_opts["max_nfev"] if c.classic_max_nfev is None else c.classic_max_nfev
    c.n_starts = ad.classic_opts["n_starts"] if c.n_starts is None else c.n_starts
    c.max_retries = ad.classic_opts["max_retries"] if c.max_retries is None else c.max_retries
    c.ml_prior_frac = ad.ml_prior_frac if c.ml_prior_frac is None else c.ml_prior_frac
    if c.start is not None:
        c.start = np.asarray(c.start, np.float64)
    return c


def _summ(r: dict, keys=("chi2", "chi2_init", "prior_chi2", "nsim", "nfev", "time_s", "success", "status")) -> dict:
    return {k: r[k] for k in keys if k in r}


class Algorithm:
    """Strategy: run(adapter, meas, ctx) -> RecipeResult.  complexity = online pipeline components + reliance
    on the training distribution (used as the tie-break of the selection rule)."""
    name = ""
    label = ""
    description = ""
    needs_ml = False
    needs_library = False
    complexity = 0

    def run(self, ad: StructureAdapter, meas, ctx: Context) -> RecipeResult:
        raise NotImplementedError

    # helpers shared by the strategies
    @staticmethod
    def _result(ad, name, p, meas, ctx, chi2=None, chi2_init=None, nfev=None, nsim=0, start=None, stages=None,
                frac=None):
        frac_p = ad.voxelize(p) if (p is not None and frac is None) else frac
        prof = ad.extract_profile(frac_p) if p is None else ad.gv.extract_profile(frac_p)
        met = ad.metrics_of_frac(frac_p) if p is None else ad.metrics_of_params(p)
        return RecipeResult(structure=ad.name, algorithm=name, params=None if p is None else np.asarray(p, float),
                            metrics={k: float(met[k]) for k in met if np.ndim(met[k]) == 0},
                            profile={k: v for k, v in prof.items()}, frac=frac_p if ctx.keep_frac else None,
                            chi2=chi2, chi2_init=chi2_init, nfev=nfev, nsim=int(nsim), start=start,
                            stages=stages or {}, param_names=ad.param_names)

    @staticmethod
    def _full_lm(ad, meas, p0, ctx, mu, sd):
        return ad.refine(meas, p0, range(ad.n_params), prior_mu=mu, prior_sigma=sd, level=ctx.level,
                         max_nfev=ctx.max_nfev, harmonics=ctx.harmonics)

    @staticmethod
    def _ml(ad, meas, ctx):
        t0 = time.time()
        r = ctx.ml_pred if ctx.ml_pred is not None else ad.ml_predict(meas, ctx.model_dir, ctx.torch_threads)
        return r, time.time() - t0

    @staticmethod
    def _projection(ad, meas, ctx):
        r, t_ml = Algorithm._ml(ad, meas, ctx)
        t0 = time.time()
        pr = ad.project(r["frac"], r["params_hat"])
        st = dict(ml=dict(time_s=t_ml, params_hat=dict(zip(ad.param_names, map(float, r["params_hat"])))),
                  projection=dict(cost=float(pr["cost"]), nfev=pr.get("nfev"), time_s=time.time() - t0))
        return np.asarray(pr["params"], np.float64), st


class Classic(Algorithm):
    name, label, complexity, needs_library = "classic", "classic OCD (reduced model library + LM)", 2, True
    description = ("library of the reduced (CLASSIC_FREE) shape model, nearest neighbour on whitened chi2, RCWA LM "
                   "of the reduced parameters with diverse restarts (gaa_recipe.ClassicLibrary.fit)")

    def run(self, ad, meas, ctx):
        lib = ad.classic_library(ctx.lib, build=ctx.build_library, workers=ctx.workers, harmonics=ctx.harmonics)
        r = ad.classic_fit(meas, lib, level=ctx.level, max_nfev=ctx.classic_max_nfev, n_starts=ctx.n_starts,
                           max_retries=ctx.max_retries, harmonics=ctx.harmonics)
        st = dict(classic=dict(_summ(r), lib_chi2=r.get("lib_chi2"), n_starts_used=r.get("n_starts_used"),
                               lib_entries=int(len(lib.params))))
        return self._result(ad, self.name, r["params"], meas, ctx, chi2=r["chi2"], chi2_init=r.get("lib_chi2"),
                            nfev=r.get("nfev"), nsim=r.get("nsim_total", r.get("nsim", 0)),
                            start=r.get("lib_params"), stages=st)


class MLOnly(Algorithm):
    name, label, complexity, needs_ml = "ml", "voxel-ML alone", 1, True
    description = "spectrum -> material voxel fractions (ensemble mean, cleaned); metrics = extract_profile(frac)"

    def run(self, ad, meas, ctx):
        r, t_ml = self._ml(ad, meas, ctx)
        frac = np.asarray(r["frac"], np.float32)
        chi2, nsim = None, 0
        if ctx.closure:
            chi2 = float(ad.gof(meas, ad.simulate_frac(frac, ctx.harmonics, predicted=True), ctx.level)["chi2"])
            nsim = 1
        st = dict(ml=dict(time_s=t_ml, params_hat=dict(zip(ad.param_names, map(float, r["params_hat"])))))
        res = self._result(ad, self.name, None, meas, ctx, chi2=chi2, nsim=nsim, stages=st, frac=frac)
        res.params = np.asarray(r["params_hat"], np.float64)       # diagnostic (ML parameter head, not the result)
        res.stages["note"] = "params = ML parameter head (diagnostic); metrics / profile from the predicted voxels"
        return res


class FullFromClassic(Algorithm):
    name, label, complexity, needs_library = "A", "A: classic -> full-parameter RCWA LM (range prior)", 3, True
    description = ("start = classic OCD result (or opts start), RCWA LM over all generator parameters with the "
                   "generator-range Gaussian prior; no ML")

    def run(self, ad, meas, ctx):
        st, nsim0 = {}, 0
        if ctx.start is not None:
            p0 = ctx.start
            st["start"] = "given"
        else:
            c = Classic().run(ad, meas, Context(**{**ctx.__dict__, "keep_frac": False}))
            p0, nsim0 = c.params, c.nsim
            st["classic"] = dict(c.stages["classic"], params=c.params_dict(), chi2=c.chi2)
        mu, sd = ad.range_prior() if ctx.prior == "range" else (None, None)
        r = self._full_lm(ad, meas, p0, ctx, mu, sd)
        st["lm"] = _summ(r)
        return self._result(ad, self.name, r["params"], meas, ctx, chi2=r["chi2"], chi2_init=r["chi2_init"],
                            nfev=r["nfev"], nsim=nsim0 + r["nsim"], start=np.asarray(p0, float), stages=st)


class FullFromML(Algorithm):
    name, label, complexity, needs_ml = "B", "B: ML voxel -> projection -> full-parameter RCWA LM (range prior)", 4, True
    description = ("ML voxels projected onto the generator parameters (voxel L2, no RCWA), then the same LM + "
                   "range prior as A")

    def run(self, ad, meas, ctx):
        if ctx.start is not None:
            p0, st = ctx.start, {"start": "given"}
        else:
            p0, st = self._projection(ad, meas, ctx)
        mu, sd = ad.range_prior() if ctx.prior == "range" else (None, None)
        r = self._full_lm(ad, meas, p0, ctx, mu, sd)
        st["lm"] = _summ(r)
        return self._result(ad, self.name, r["params"], meas, ctx, chi2=r["chi2"], chi2_init=r["chi2_init"],
                            nfev=r["nfev"], nsim=r["nsim"], start=np.asarray(p0, float), stages=st)


class MLPrior(Algorithm):
    name, label, complexity, needs_ml = "P", "P: ML prior hybrid (projection = start and prior mean)", 5, True
    description = ("B's projection as start and Gaussian prior mean, sigma = ml_prior_frac x range or a calibrated "
                   "prior_sigma (ML as an informative prior)")

    def run(self, ad, meas, ctx):
        if ctx.start is not None:
            p0, st = ctx.start, {"start": "given"}
        else:
            p0, st = self._projection(ad, meas, ctx)
        sd = ctx.prior_sigma if ctx.prior_sigma is not None else ctx.ml_prior_frac * ad.R.RANGE
        r = self._full_lm(ad, meas, p0, ctx, p0, np.asarray(sd, np.float64))
        st["lm"] = _summ(r)
        st["prior_sigma"] = dict(zip(ad.param_names, map(float, np.broadcast_to(sd, (ad.n_params,)))))
        return self._result(ad, self.name, r["params"], meas, ctx, chi2=r["chi2"], chi2_init=r["chi2_init"],
                            nfev=r["nfev"], nsim=r["nsim"], start=np.asarray(p0, float), stages=st)


ALGORITHMS = {a.name: a for a in (Classic(), MLOnly(), FullFromClassic(), FullFromML(), MLPrior())}


# =========================================================================== entry point
def run(structure, meas_spec, algorithm: str | None = None, **opts) -> RecipeResult:
    """Run one recipe algorithm on one measured spectrum (5, W).  See the module docstring for opts."""
    ad = get_adapter(structure)
    algo = ALGORITHMS[(algorithm or default_algorithm(ad.name))]
    meas = np.asarray(meas_spec, np.float64)
    if meas.shape[0] != 5 or meas.ndim != 2:
        raise ValueError(f"meas_spec must be (5, W), got {meas.shape}")
    ctx = _context(ad, opts)
    t0 = time.time()
    res = algo.run(ad, meas, ctx)
    res.time_s = time.time() - t0
    res.settings = _jsonable(dict(level=ctx.level, harmonics=ctx.harmonics or getattr(ad.gs, "HARMONICS", None),
                                  factorization=getattr(ad.gs, "FACTORIZATION", None), max_nfev=ctx.max_nfev,
                                  prior=ctx.prior if algo.name in ("A", "B") else ("ml" if algo.name == "P" else None),
                                  classic=dict(max_nfev=ctx.classic_max_nfev, n_starts=ctx.n_starts,
                                               max_retries=ctx.max_retries) if algo.needs_library else None,
                                  ml_prior_frac=ctx.ml_prior_frac if algo.name == "P" else None,
                                  algorithm_label=algo.label))
    return res


def describe() -> dict:
    return dict(default=DEFAULT_ALGORITHM, structure_defaults=STRUCTURE_DEFAULTS,
                algorithms={k: dict(label=a.label, description=a.description, needs_ml=a.needs_ml,
                                    needs_library=a.needs_library, complexity=a.complexity)
                            for k, a in ALGORITHMS.items()},
                structures={k: dict(description=v.description, recipe=v.recipe_mod, ml=f"{v.ml_mod}.{v.ml_class}",
                                    model_dir=v.model_dir, classic_lib=v.classic_lib,
                                    model_available=os.path.isdir(os.path.join(ROOT, v.model_dir)),
                                    library_available=os.path.exists(os.path.join(ROOT, v.classic_lib)))
                            for k, v in ADAPTERS.items()})


# =========================================================================== CLI
def _load_meas(a, ad):
    truth = None
    if a.spec:
        S = np.load(a.spec)
        S = S[a.row] if S.ndim == 3 else S
    else:
        d = np.load(a.db or ad.db)
        split = d["split"]
        idx = np.arange(len(split)) if a.split == "all" else np.flatnonzero(split == {"test": 2, "val": 1}[a.split])
        if a.max_n:
            idx = idx[:a.max_n]     # 03's --max-test / n_eval: the noise draw depends on the set size
        S_true = d["spectra"].astype(np.float64)[idx]
        S = ad.gs.add_noise(S_true, np.random.default_rng(a.noise_seed), a.noise_level)[a.row] \
            if a.noise_seed is not None else S_true[a.row]
        truth = d["params"].astype(np.float64)[idx][a.row]
    return np.asarray(S, np.float64), truth


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print adapters / algorithms / defaults and exit")
    ap.add_argument("--structure", default="gaa", choices=sorted(ADAPTERS))
    ap.add_argument("--algo", default=None, choices=sorted(ALGORITHMS), help="default: DEFAULT_ALGORITHM")
    ap.add_argument("--spec", default=None, help=".npy measured spectrum (5, W) or stack (N, 5, W) with --row")
    ap.add_argument("--db", default=None, help="take the spectrum from a DB (default: the adapter's DB)")
    ap.add_argument("--split", default="test", choices=("test", "val", "all"))
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=None, help="DB spectra: seeded instrument noise over the split")
    ap.add_argument("--noise-level", type=float, default=1.0)
    ap.add_argument("--max-n", type=int, default=0, help="DB input: first n rows of the split (as 03 --max-test)")
    ap.add_argument("--start", default=None, help=".npy start parameters (skips the classic / projection stage)")
    ap.add_argument("--max-nfev", type=int, default=None)
    ap.add_argument("--harmonics", type=int, nargs=2, default=None)
    ap.add_argument("--prior", default="range", choices=("range", "none"))
    ap.add_argument("--ml-prior-frac", type=float, default=None)
    ap.add_argument("--lib", default=None)
    ap.add_argument("--build-library", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--models", default=None)
    ap.add_argument("--closure", action="store_true", help="ml: RCWA closure chi2 of the predicted voxels")
    ap.add_argument("--truth", action="store_true", help="DB input: add metric errors vs the DB truth")
    ap.add_argument("--out", default=None, help="JSON output (default: stdout summary)")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if a.list:
        print(json.dumps(describe(), indent=1, ensure_ascii=False))
        return 0
    ad = get_adapter(a.structure)
    meas, truth = _load_meas(a, ad)
    opts = dict(harmonics=a.harmonics, max_nfev=a.max_nfev, prior=a.prior, ml_prior_frac=a.ml_prior_frac,
                lib=a.lib, build_library=a.build_library, workers=a.workers, model_dir=a.models, closure=a.closure,
                keep_frac=False)
    if a.start:
        opts["start"] = np.load(a.start)
    res = run(ad.name, meas, a.algo, **opts)
    out = res.to_dict(include_profile=bool(a.out))
    if a.truth and truth is not None:
        out["metric_errors_vs_truth"] = _jsonable(res.metric_errors(truth))
        out["truth_params"] = _jsonable(dict(zip(ad.param_names, truth)))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        print(f"-> {a.out}")
    print(json.dumps({k: out[k] for k in ("structure", "algorithm", "chi2", "chi2_init", "nfev", "nsim", "time_s")}))
    if "metric_errors_vs_truth" in out:
        print("metric errors vs truth:", json.dumps({k: round(v, 3) for k, v in out["metric_errors_vs_truth"].items()
                                                     if v is not None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
