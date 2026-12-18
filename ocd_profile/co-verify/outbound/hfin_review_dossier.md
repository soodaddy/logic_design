# BCAT Saddle-Fin Height (H_fin) from OCD Spectra — Certified Recipe: Independent Co-Verification Dossier

> **Purpose.** Give an independent AI reviewer a compact, self-contained specification of our answer to the question
> *"How can BCAT fin height H_fin be obtained from OCD spectra — always?"*, together with `hfin_review_data.json`
> (every number below is in that file) and `hfin_recompute.py` (stdlib-only recomputation of the headline statistics).
> This is the counterpart of your `review_dossier.md` / `review_data.json`: there you proposed an architecture and we
> red-teamed it; here we propose a recipe and ask you to red-team it.

---

## 0. Instructions for the Reviewer (independent red-team prompt)

Review this document together with `hfin_review_data.json` as an **adversarial OCD metrologist / inverse-problem
statistician / DRAM process engineer**. Do not summarize or praise. Attack the claims in §4 along six dimensions:

1. **Forward model & optics** — Is a 13-parameter trench model with RCWA (nv2 factorization, harmonics (2,2)) an
   adequate basis for a *certificate*? Which unmodelled physics would bias H_fin while keeping χ² ≈ 1?
2. **Statistics of the certificate** — Are the five criteria (§3.2) individually sound and jointly sufficient for the
   claim "a certified value's 99.7 % interval contains the truth"? Is the 99 % χ² gate with dof = N − n_free correct
   when a Gaussian range prior and AOI priors enter the objective? Is the profile-likelihood interval (local grid +
   frozen-Jacobian Gauss–Newton for most cases) trustworthy?
3. **Nuisance parameters / systematic error** — We found and fixed an AOI blind zone (§6). Which *other* instrument
   systematics (polarizer/analyzer azimuth, wavelength calibration, NA / AOI spread, n,k of Si/SiO₂/Si₃N₄, stage tilt,
   spot overfill) produce the same mechanism — a signature mostly absorbed by geometry parameters? Rank them and,
   where possible, estimate P(certified ∧ wrong) with the Jacobian logic of §6.
4. **Experimental design & evidence** — 10 in-model cases with 10 noise draws (v1), 10 cases / 5 noise draws (M4, M5),
   truths partly equal to the prior mean (5 of 13 parameters in E cases). Is the evidence enough for the claims as
   worded? What minimal additional experiment would most change your confidence?
5. **Fab reality** — Window: after WL trench etch, before gate oxide (bare Si/SiO₂/Si₃N₄, no metal). Is the ext
   configuration (adds 65° φ = 90° N/C/S) available on HVM OCD tools? Throughput of a 15-parameter RCWA regression
   (≈ 170 RCWA solves per site) vs. library/ML approaches? Tilted 6F² AA approximated by a mirror-symmetric cell — how
   large is that model error for H_fin?
6. **Alternatives** — Is there a simpler or more robust route to a guaranteed H_fin (e.g. differential pre/post STI
   recess measurement, dedicated 1D targets, hybrid with CD-SAXS for D_sti, TEM-anchored bias correction)?

**Requested output**
- Verdict per claim C1–C8: `SOUND` / `QUESTIONABLE` / `FLAWED`, each with a quantitative argument.
- Ranked **Top-5 failure modes** of the recipe that the certificate would *not* catch.
- Concrete fixes (new nuisance parameters, tests, experiments) and the expected cost in H_fin precision.
- Please check numbers against `hfin_review_data.json` (run `python3 hfin_recompute.py`) and flag any inconsistency
  between this dossier, the JSON, and the attached reports.
- `attachments/` contains our internal verification report (`verification_hfin.md`). Please form your own judgement
  first; then say where you disagree with it.

---

## 1. Problem and structure

- **Target.** H_fin = D_sti − D_act (STI recess below the Si active recess in the WL trench, i.e. the saddle-fin
  height) of a DRAM BCAT 6F² cell array, **after WL trench etch, before gate oxidation** (no metal). Range 15–45 nm.
- **Model.** Unit cell PX 40 nm (WL pitch, x) × PY 32 nm (AA/STI alternation, y); voxels 50 (z, 5 nm) × 32 × 32;
  materials air / Si / SiO₂ / Si₃N₄. 13 geometry parameters: t_hm, t_pad, hm_dcd, cd_top, swa, bow, bow_pos, rnd,
  d_si, **h_fin**, dcd_sti, w_aa, aa_tap. Classic OCD uses 9 (bow = rnd = dcd_sti = 0). Tilted 6F² AA is approximated
  by a mirror-symmetric cell (documented limitation).
- **Forward model.** Own RCWA, nv2 normal-vector factorization, harmonics (2,2), mirror symmetry, 49 wavelengths
  250–850 nm. Absolute convergence bias vs. high-order reference is 94–125 σ at λ ≥ 400 nm (irrelevant in-model,
  decisive for real data — see §8).
- **Channels.** `base` = Rxx, Ryy at normal incidence + N/C/S at 65°, φ = 0 (5 × 49). `ext` = base + N/C/S at 65°,
  φ = 90° (8 × 49). Noise: project instrument model (`spectra.add_noise`); φ = 90° block is an independent draw.
- **Where we started.** Local CRB 3σ(h_fin) was already ≤ 0.8 nm (base) and ≤ 0.37 nm (ext), but ML alone gave
  3σ 3.88 nm and classic 9-parameter OCD 4.3 nm (L0 limit 1.5 nm, 1a TMU target 0.60 nm). The information is in the
  spectrum; what was missing was a *solver plus a certificate*.

## 2. Role of SDF-Voxel (our audit of your proposal's representation)

We re-implemented an SDF (signed-distance) voxel layer and checked it (`sdf_voxel_checks` in the JSON):
- As a **forward-model representation** it gives the same spectra as the area-weighted voxelizer (worst 0.49 σ) but is
  slower; *threshold* rasterization has zero gradient for most sub-voxel steps and must not be used in regression.
- Its real value is **level-set H_fin extraction** (D_sti − D_act from φ = 0 crossings; 5–6× more robust to voxel
  noise than window metrics; agrees with the parameter h_fin to ≤ 2.5 × 10⁻⁴ nm), cross-section visualization, and a
  path to free-form shapes.
- Conclusion: the H_fin bottleneck is the **inverse problem and its certification**, not the representation.

## 3. Recipe (v2.1, recommended = M5)

### 3.1 Steps
1. Measure the `ext` configuration.
2. Two starts: (a) ML spectrum → voxel → projection onto the 13-parameter generator; (b) classic 9-parameter result.
3. Levenberg–Marquardt RCWA regression of the **13 geometry parameters + AOI at φ = 0 and AOI at φ = 90°**
   (`full13a2`, 15 free) with Gaussian range priors on geometry and AOI prior N(65°, 0.05°) per azimuth.
4. Certificate (§3.2).
5. If refused: one polish retry (more LM iterations from the best point), then re-certify.
   Output = certified value + 99.7 % interval, or **refusal** with reasons (interval flagged invalid if χ² failed).

### 3.2 Certificate (all must pass)
1. χ²_red ≤ 99 % quantile of χ²(dof)/dof, dof = N − n_free (N = 392 for ext). If this fails, the interval is
   reported as INVALID (computed under a rejected model).
2. Profile likelihood of h_fin closed and unimodal (local Δχ² grid ±3.5 σ + wide scan 15–45 nm).
3. Posterior/prior variance ratio < 0.1 (data-dominated). Documented as non-binding for h_fin.
4. ≥ 2 starts converge to the gate and agree within 1 σ (single-start convergence is refused).
5. |AOI_hat − 65°| ≤ 0.15° for each azimuth, else refuse ("recalibrate").

## 4. Claims to attack

| # | Claim |
|---|---|
| C1 | In-model, the certified recipe recovers H_fin with RMSE < 0.1 nm and 99.7 % intervals ≈ ±0.15–0.20 nm over h 18–40 nm (1a TMU 0.60 nm, L0 1.5 nm). |
| C2 | ML-only and classic 9-parameter OCD cannot be certified; their errors (RMSE 0.83 / 2.14 nm) are 10–40× worse. |
| C3 | Model incompleteness (solving with the classic 9-parameter model) is refused by the χ² gate; without the certificate it would have reported a precise but wrong value. |
| C4 | With AOI fixed (v1, M3) the ext recipe certifies wrong values for AOI errors of 0.03–0.05° (P up to 0.20); AOI fixed is therefore excluded. |
| C5 | One shared AOI nuisance (M4) removes the common-AOI blind zone (P(cert ∧ wrong) = 0.0026 at all ε ≤ 0.15°) at +5.4 % CRB cost, but leaves an azimuth-dependent blind zone (P up to 0.09). |
| C6 | Two AOI nuisances (M5) remove both blind zones (P ≤ 0.003 for all error shapes, h 28 nm linearization) at +3 % posterior-σ cost vs. M4; in direct RCWA runs (10 cases, 5 noise draws, h 18–40, AOI errors up to ±0.07°) 10/10 were certified on first pass and 10/10 intervals covered the truth. |
| C7 | "Always" is defensible only as: **in-model** (geometry family, optical constants, noise model correct; AOI prior σ ≥ 0.05°), a reported value's 99.7 % interval contains the truth; otherwise the recipe refuses. Unmodelled instrument systematics, out-of-family shapes and RCWA convergence bias are **outside** the guarantee. |
| C8 | The base configuration (no φ = 90°) reaches 3σ 0.43 nm (meets 0.60 nm) and is AOI-insensitive (dh/dAOI ≈ 0.45–0.5 nm/°), but has weak power to detect systematic errors. |

## 5. Experiments

- **Truth / noise.** E1–E5: nominal structure with h_fin 18 / 24 / 28 / 34 / 40 nm; T1–T4: DB test-split structures;
  S3: range edge. Noise seed = `[20261219, case]` (`noise_seeds_aoi_cases`).
- **Systematic-error cases.** S1: E3 measured at AOI 65.1°, modelled at 65°. S2: E3 solved with the classic 9-parameter
  model. A1–A5: common AOI offsets (A1 = E2 at 65.04°, A2 = E3 at 65.10° (= S1), A3 = E3 at 64.95°, A4 = E3 at 64.90°, A5 = E3 at 65.05°).
  B1–B6: azimuth-dependent AOI errors (φ0/φ90 = 65.00/65.07, 65.07/65.00, 65.00/64.93, nominal, and h 18 / 40 with
  φ90 +0.07°).
- **Starts never use the truth.** Starts are the ML projection and the classic result (AOI starts at 65.0°).
- **Linear analysis.** Whitened Jacobian at E3 (h 28 nm): bias of h under an unmodelled AOI error ε, non-centrality λ
  of χ², and P(certified ∧ wrong) = P(pass gate) × P(|h_hat − h| > 3σ | pass) under the Gaussian noise model.

## 6. Results (all from `hfin_review_data.json`; nm)

### 6.1 v1 (AOI fixed), in-model cases (E1–E5, T1–T4, S3; 10 noise draws)

| Method | RMSE | max \|err\| | Certified first pass → final | 99.7 % coverage of certified |
|---|---|---|---|---|
| M0 ML only | 0.831 | 1.379 | — | — |
| M1 classic 9-param | 2.139 | 3.967 | — | — |
| M2 base, 13 param | 0.142 | 0.374 | 8 → 9 (T1 refused: truth χ²_red 1.256 itself, P = 0.004) | 9/9 |
| M3 ext, 13 param | **0.050** | **0.099** | 5 → 10 | 10/10 |

Paired bootstrap: M3 − M1 RMSE −2.09 nm, 95 % CI [−2.84, −1.12]. CD(z) profile RMSE of M3 solutions: AA row
0.01–0.08 nm, STI row 0.00–0.12 nm (M1: 0.57–1.51 / 0.54–2.46).

### 6.2 Refusals (systematic error present)

| Case | Result | χ²_red / gate | 99.7 % interval (invalid when χ² fails) |
|---|---|---|---|
| S2 base (classic model) | refused, h 27.103 (truth 28) | 14.06 / 1.227 | [26.68, 27.37] — excludes truth |
| S2 ext (classic model) | refused, h 26.723 | 26.03 / 1.176 | [26.69, 26.72] — excludes truth |
| S1 ext (AOI +0.1°) | refused, h 27.837 | 1.719 / 1.177 | [27.66, 27.98] — excludes truth |
| S1 base (AOI +0.1°) | refused (marginal), h 28.429 | 1.243 / 1.229 | AOI contributes only +0.055 nm; rest is noise |

### 6.3 Counterexample and fixes (v1 → v2 → v2.1)

- **Counterexample (found by our verifier).** A1 = E2 measured at AOI 65.04°: M3 certifies **23.830, interval
  [23.681, 23.978]**, χ²_red 1.100 < 1.177 — truth 24.000 is outside. Linear analysis (ext, AOI fixed):
  dh/dAOI = −2.86 nm/°, 79 % of the AOI signature is absorbed by geometry parameters; P(cert ∧ wrong) = 0.077 /
  0.158 / 0.197 at ε = 0.03 / 0.04 / 0.05°.
- **M4 (one AOI nuisance).** Same A1 data: certified 23.897, [23.746, 24.058] (contains 24), AOI_hat 65.033°.
  P(cert ∧ wrong) = 0.0026–0.0027 at every ε ≤ 0.10° (the in-model floor). CRB 3σ 0.159 → 0.168 (+5.4 %). If the AOI prior is narrower than the
  true calibration (σ 0.01°), the blind zone returns (max P 0.177).
  Residual blind zone: AOI error on one azimuth only — max P 0.084 (φ0 only) / 0.092 (φ90 only).
- **M5 (two AOI nuisances).** Max P(cert ∧ wrong) 0.0026–0.0029 for common, φ0-only and φ90-only errors;
  posterior 3σ 0.173 at h 28 (M4 0.168).

### 6.4 Direct RCWA runs with AOI nuisances

| Set | Method | Cases (noise draws) | RMSE | max \|err\| | Certified first → final | Certified ∧ wrong |
|---|---|---|---|---|---|---|
| A1–A5 + E1–E5 | M4 | 10 (5) | 0.085 | 0.103 | 9 → 10 | 0 |
| A1–A3 + E1–E5 | M3 (AOI fixed) | 8 (5) | 0.129 | 0.236 | 4 → 6 | **1 (A1)** |
| B1–B6 + E1, E2, E4, E5 | M4 | 10 (5) | 0.111 | 0.206 | 6 → 7 | 0 (B1–B3 refused by χ²) |
| B1–B6 + E1, E2, E4, E5 | **M5** | 10 (5) | **0.078** | **0.101** | **10 → 10** | **0** |

- M5 AOI recovery: φ0 error −11.0 … +13.0 m° (σ_post ≈ 9 m°), φ90 ≤ 11.9 m° (σ_post 6–7 m°); all < 2 σ.
- M4 on B1–B3 was biased by ±0.11 nm as predicted (prediction within 0.007 nm) and refused only because the E3 noise
  draw has a high χ² (395.5 / 378); the linear pass probability at 0.07° one-azimuth error is 0.61, so B2/B3 would
  usually have been certified-and-wrong. On B5/B6 (h 18 / 40) M4 was certified and covered; the E3-based linear
  prediction of the M4 bias failed at h 40 (−0.109 predicted vs −0.039 observed).

## 7. What we believe is defensible (C7, final wording)

> With the ext configuration, a 13 + 2 regression (geometry + AOI per azimuth), the five-criterion certificate and one
> polish step: **in-model** (correct geometry family, optical constants and noise model; AOI prior σ ≥ 0.05°) a
> reported value's 3σ interval (half-width 0.15–0.20 nm) contains the truth with nominal 99.7 %. Evidence: linear
> P(cert ∧ wrong) ≤ 0.003 for common and azimuth-dependent AOI errors (h 28 nm linearization); no certified-and-wrong
> case in direct runs (v1 M3 in-model 10 cases / 10 noise draws; M4 15; M5 10 cases / 5 noise draws). The 99.7 %
> calibration itself is **not** statistically confirmed (sample too small). AOI beyond 0.15° → refused (recalibrate);
> χ² failure → interval marked invalid. Outside the guarantee: un-parameterized instrument systematics
> (polarization, wavelength, NA, n/k), out-of-family shapes, RCWA convergence bias — to be controlled by STEM audit
> and tool-calibration specs.

## 8. Known weaknesses (please go beyond these)

1. **In-model only.** Measurement and regression share the same RCWA path; RCWA absolute bias (94–125 σ at λ ≥ 400 nm
   vs. high order) would dominate χ² on real data → convergence/n,k calibration first.
2. **Absorbable systematics.** Any unmodelled effect whose signature is mostly absorbed by geometry parameters passes
   the χ² gate (the AOI story generalizes). Only AOI has been parameterized.
3. **Profile-likelihood approximation.** Local profile is warm-start LM only for E3; others use frozen-Jacobian GN
   (σ_profile / σ_CRB 0.99–1.06 where checked). The wide 15–45 nm scan is a GN linearization and could miss a
   distant minimum.
4. **Small samples.** 5 independent noise draws for M4/M5; 99.7 % coverage cannot be confirmed. E-case truths share
   5 of 13 parameters with the prior mean.
5. **Polish stage** was added after seeing first-pass results (no truth used, but a post-hoc design change).
6. **Criterion 3** never fired; criterion 4 relies on two starts that are not fully independent (both data-derived).
7. **Symmetric cell** approximation of the tilted 6F² AA; no WL recess / overlay / damaged layer / Δn(z) in STI.
8. **Throughput.** ≈ 160–170 RCWA solves per site (~2 s each, single thread) for M5.

## 9. Packet contents

| File | Content |
|---|---|
| `hfin_review_dossier.md` | this document |
| `hfin_review_data.json` | all numbers: per-case rows (truth, params, every method, certificate fields, first-pass vs final), summaries, bootstrap, linear AOI analysis (P vs ε, prior σ, azimuth splits), SDF checks, noise seeds, sha256 provenance |
| `hfin_recompute.py` | stdlib-only recomputation of §6 statistics and χ² gates from the JSON |
| `attachments/hfin_metrology.md` | full method/result report (Korean) |
| `attachments/verification_hfin.md` | internal independent verification incl. the AOI counterexample (Korean) |
| `attachments/dram_sdf_voxel.md` | SDF-Voxel audit (Korean) |
| `attachments/hfin_recipe.py`, `attachments/dram_sdf.py` | recipe/certificate and SDF code (reference; depends on the project's RCWA engine, not runnable standalone) |
