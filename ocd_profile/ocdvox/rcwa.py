"""2D-periodic RCWA (Fourier modal method) for voxelised layered gratings.

Conventions (identical to ocdvox.tmm, SPEC section 3)
-----------------------------------------------------
* time dependence exp(-i w t), N = n + i k (k >= 0), eps = N^2;
* lab frame (x, y, z) right-handed, z up; the light comes from the superstrate (z > top)
  travelling towards -z.  Inside the code the depth coordinate zeta = -z is used;
* in-plane wave vector of the incident wave  k_par = n_sup k0 sin(theta) (cos phi, sin phi);
* polarisation basis (Fujiwara / Azzam-Bashara): s = (-sin phi, cos phi, 0) common to
  incident and reflected waves, p = s x k_hat for each wave, i.e. (p, s, k_hat) is right-handed.
  At theta = 0, phi = 0:  s = +y,  p_incident = -x,  p_reflected = +x
  (p is the x-polarisation, s the y-polarisation; the overall sign of a basis vector shared
  by incident and reflected waves does not change any Jones element).  For an isotropic
  interface this gives the Fujiwara Fresnel coefficients, r_p = -r_s at normal incidence.
* returned Jones matrix J[w] = [[r_ss, r_sp], [r_ps, r_pp]] with J[out, in], index 0 = s,
  1 = p:  (E_s, E_p)_reflected = J @ (E_s, E_p)_incident  (zero order, field amplitudes),
  phase referenced to the top surface of frac_layers[0] (dropped top layers that equal the
  superstrate are compensated analytically).

Method
------
* Fourier expansion with (2Mx+1)(2My+1) plane waves, orders p = -Mx..Mx, q = -My..My,
  k_x = k_x0 + p lambda/Px, k_y = k_y0 + q lambda/Py (normalised by k0).
* Permittivity Fourier coefficients: eps(x,y) = sum_m eps_m(lambda) f_m(x,y), so the
  convolution ("Toeplitz") matrix of every layer is sum_m eps_m(lambda) [[f_m]] where [[f_m]] is
  built once per layer from the FFT of the material-fraction map (no FFT per wavelength).
  The voxel map is treated as an exact staircase of homogeneous voxels (each voxel = linear
  fraction-weighted eps): Fourier coefficient = DFT * sinc(p/Nx) sinc(q/Ny) * exp(-i pi (p/Nx+q/Ny))
  (voxel centres at (i+0.5) P/N).
* Fourier factorisation (keyword `factorization`):
  - "laurent" (Rumpf "convolution matrix" formulation): E = [[eps]] in the curl-H
    equation and E^-1 = inv([[eps]]) for E_z.  Partial voxels = arithmetic (parallel) mixing.
  - "nv" (DEFAULT since SPEC v1.2): normal-vector method (Schuster et al., JOSA A 24,
    2880 (2007); Goetz et al. 2008 automated field): in-plane tensor E_ij = [[eps]] - sym(Delta [[n_i n_j]]),
    Delta = [[eps]] - [[1/eps]]^-1, [[1/eps]] = sum_m eps_m^-1 [[f_m]] (still linear in the
    per-layer fraction FFTs - no FFT per wavelength); E_z keeps Laurent (z is tangential to
    vertical walls).  The projector field N = n n^T is a smooth, branch-free function of the
    fraction maps (multi-scale Gaussian structure tensor of the exact staircase spectrum,
    soft-normalised N = T/(tr T + eta), physical blur lengths -> grid independent); see
    _normal_tensor_coeffs.  (v1.3: replaces a thresholded field that made spectra jump.)
    Converges much faster for lambda >= 350 nm (see reports/optics_expert.md); same cost.
  Li's separable inverse rule is not applicable to arbitrary voxel shapes.
* Field equations (normalised z' = k0 zeta, h = Z0 H in the depth frame):
      d e/dz' = i P h,   d h/dz' = i Q e,   e = (Ex, Ey), h = (Hx, Hy) Fourier vectors,
      P = [[Kx Ei Ky, I - Kx Ei Kx], [Ky Ei Ky - I, -Ky Ei Kx]],
      Q = [[-Kx Ky, Kx^2 - E], [E - Ky^2, Ky Kx]].
* No eigen-decomposition: the voxel slices are thin (5 nm), so the layer transfer matrix is
  obtained from entire matrix functions of A = PQ via a truncated Taylor series
      C = cos(sqrt(A) d), S = sin(sqrt(A) d)/sqrt(A), S2 = (1 - C) A^-1,
      [e;h](bottom) = [[C, i S P], [i Q S, I - Q S2 P]] [e;h](top),
  with sub-division so that ||A|| (k0 d)^2 <= S_MAX (bounded evanescent growth, < e^1.5).
  This is exact to ~1e-15 and 5-10x faster than batched zgeev on the same matrices.
  Uniform layers use the analytic per-order expressions (cos(kz d) etc.) - fast path.
* Stable cascading: the upward-looking reflection matrix R (v = R u) of everything below is
  carried in a fixed "reference wave" basis  e = u + v, h = Y0 (u - v),  Y0 = [[0,-I],[I,0]]
  (normal-incidence air admittance for every order).  Because J*Y0 is Hermitian positive,
  R is a contraction for any passive load, so the recursion
      R_top = (Tw22 - R Tw12)^-1 (R Tw11 - Tw21)
  (Redheffer star product of the layer S-matrix with a reflection-only load) never
  overflows; only one 2N x 2N solve per (sub)layer and wavelength.  The superstrate
  reflection matrix is obtained at the end by one more change of basis.
* Batched over wavelengths (and layers for the series), consecutive identical layers merged,
  layers identical to the superstrate (top) / substrate (bottom) dropped.
* v2.0 (GAA), opt-in `symmetry=True`: for voxel maps that are mirror symmetric about the cell
  centre (x and/or y, checked to 1e-12) and incidences that keep the mirror (kx0 = 0 for the
  x mirror, ky0 = 0 for the y mirror), P', Q' and all reference-basis matrices are block
  diagonal in the mirror-parity sectors (E polar vector: (Ex, Ey) parities (+,-) or (-,+) per
  mirror).  Only the sectors excited by the zero-order x/y incident fields are solved
  (normal incidence: 2 of 4 sectors of size ~N/2; 65 deg / phi = 0: 2 sectors of size N), with
  the reduced P', Q' built directly from the N x N blocks (_reduced_PQ).  Agreement with the
  full solve ~1e-14 in J.  The default (symmetry=False) path is unchanged bit for bit.
* Metals (v2.0 check): nothing in the formulation assumes Re eps > 0; RCWA = TMM to 1e-15 for
  W/TiN/HfO2/SiGe/poly-Si stacks, energy conservation 1e-13 with lossless Re eps = -10 / -40
  gratings (scripts/check_gaa_optics.py).
* v3.0 (DRAM, scripts/check_dram_optics.py, reports/dram_optics_expert.md):
  - memory: the NV tensor ([[1/eps]], Delta, E_ij) is assembled in blocks of layers
    (NV_BLOCK_BYTES); peak memory of deep stacks roughly halved, results bit for bit unchanged
    (contact hole, GAA and DRAM prototypes checked with array_equal).
  - opt-in factorization="nv2": the NV normal field is sampled on the half-cell shifted grid with
    a negligible soft-normalisation floor (NV2_ETA).  For lamellar (1D) layers this is Li's
    inverse rule; a deep 1D air trench in Si converges at Mx = 4 to ~2 sigma (default "nv": ~90
    sigma, the unshifted grid puts N = 0 on the mirror lines).  For 2D (trench x AA/STI) layers
    the gain is small; "nv" stays the default everywhere.
"""
from __future__ import annotations

from math import factorial

import numpy as np

S_MAX = 2.0        # max ||A||_inf (k0 d)^2 per sub-step
SERIES_TOL = 1e-16
MEM_BUDGET = 2.5e6  # bytes per (W, chunk, 2N, 2N) work array (small = cache friendly)


# ----------------------------------------------------------------------------------------
# structure preprocessing
# ----------------------------------------------------------------------------------------
def _orders(harmonics):
    Mx, My = int(harmonics[0]), int(harmonics[1])
    q, p = np.meshgrid(np.arange(-My, My + 1), np.arange(-Mx, Mx + 1), indexing="ij")
    return p.ravel(), q.ravel()  # index n = (q+My)(2Mx+1) + (p+Mx)


def _conv_index(p, q, nx, ny):
    dp = p[:, None] - p[None, :]
    dq = q[:, None] - q[None, :]
    if 2 * (p.max() - p.min()) + 1 > nx or 2 * (q.max() - q.min()) + 1 > ny:
        raise ValueError(f"harmonics too high for a {ny}x{nx} grid (need N >= 4M+1)")
    fac = (np.sinc(dp / nx) * np.sinc(dq / ny)
           * np.exp(-1j * np.pi * (dp / nx + dq / ny)))
    return dq % ny, dp % nx, fac


def _prepare(frac_layers, thick_nm, harmonics, tol=1e-6, uniform_fast_path=True):
    """Classify / merge layers. Returns list of layer dicts and conv matrices (Lp, M, N, N)."""
    frac = np.asarray(frac_layers, dtype=np.float64)
    if frac.ndim != 4:
        raise ValueError("frac_layers must be (L, ny, nx, n_mat)")
    L, ny, nx, M = frac.shape
    d = np.broadcast_to(np.asarray(thick_nm, dtype=np.float64), (L,)).copy()
    # merge consecutive identical layers
    groups = []
    for l in range(L):
        if d[l] <= 0:
            continue
        if groups and np.max(np.abs(frac[l] - frac[groups[-1][0]])) < tol:
            groups[-1][1] += d[l]
        else:
            groups.append([l, d[l]])
    p, q = _orders(harmonics)
    layers, pat_src = [], []
    for l, dd in groups:
        f = frac[l]
        span = f.max(axis=(0, 1)) - f.min(axis=(0, 1))
        if uniform_fast_path and np.all(span < tol):
            layers.append(dict(kind="u", comp=f.mean(axis=(0, 1)), d=dd))
        else:
            layers.append(dict(kind="p", idx=len(pat_src), d=dd))
            pat_src.append(l)
    if pat_src:
        iq, ip, fac = _conv_index(p, q, nx, ny)
        F = np.fft.fft2(frac[pat_src], axes=(1, 2)) / (nx * ny)    # (Lp, ny, nx, M)
        conv = F[:, iq, ip, :] * fac[None, :, :, None]              # (Lp, N, N, M)
        conv = np.ascontiguousarray(np.moveaxis(conv, 3, 1))        # (Lp, M, N, N)
        aux = dict(frac=frac[pat_src], iq=iq, ip=ip, fac=fac)
    else:
        conv = np.zeros((0, M, p.size, p.size), np.complex128)
        aux = None
    return layers, conv, (p, q), aux


# NV normal-field parameters (physical units -> independent of the voxel grid)
NV_SIGMAS_NM = (4.0, 12.0, 30.0)   # Gaussian blur scales of the fraction maps
NV_WEIGHTS = (1.0, 1.0, 1.0)       # weights of the per-scale normalised structure tensors
NV_ETA = 0.02                      # soft-normalisation floor: N = T / (tr T + eta)
NV_GRID = 64                       # real-space evaluation grid of the smooth tensor field
NV_BLOCK_BYTES = 1.6e7             # layer-block size of the NV tensor assembly (memory only, v3.0)
NV2_ETA = 1e-6                     # factorization "nv2" (v3.0, opt-in): floor << tr T on the offset grid


def _exact_staircase_coeffs(frac, kx, ky):
    """Exact Fourier coefficients of the piecewise-constant voxel maps at integer orders
    (kx, ky) (any magnitude):  c = DFT[k mod n] * sinc(k/n) * exp(-i pi k/n) per axis.
    frac (Lp, ny, nx, M) -> (Lp, len(ky), len(kx), M)."""
    Lp, ny, nx, M = frac.shape
    F = np.fft.fft2(frac, axes=(1, 2)) / (nx * ny)
    F = F[:, (ky % ny)[:, None], (kx % nx)[None, :], :]
    fx = np.sinc(kx / nx) * np.exp(-1j * np.pi * kx / nx)
    fy = np.sinc(ky / ny) * np.exp(-1j * np.pi * ky / ny)
    return F * fy[None, :, None, None] * fx[None, None, :, None]


def _normal_tensor_coeffs(frac, px, py, dq, dp, eta=None, offset=False):
    """Fourier coefficients (Lp, N, N, 3) of the smooth normal-projector field
    (Nxx, Nxy, Nyy) used by the normal-vector (NV) factorisation.

    Construction - a smooth (C-infinity) function of the material-fraction maps, no branches:
      1. exact staircase Fourier coefficients of every fraction map (grid independent: the
         same staircase sampled on 32x32 or 64x64 gives identical coefficients);
      2. for each scale s: g_m = grad(G_s * f_m) (spectral), normalised by sqrt(2 pi) sigma_s
         so a unit step has peak |g| = 1;  T_s = 1/2 sum_m g_m g_m^T  (structure tensor);
      3. T = sum_s w_s T_s / sum_s w_s;  N = T / (tr T + eta)   (soft normalisation:
         N -> n n^T at interfaces, N -> 0 (Laurent locally) where there is no boundary);
      4. N evaluated on a fixed NV_GRID x NV_GRID real-space grid and Fourier transformed.
    Fine scales give the sharp normal at the interfaces, coarse scales extend the field
    smoothly into the interior, so the projector is continuous and differentiable in the
    geometry (fixes the threshold-switching jumps of the earlier implementation).

    v3.0 (DRAM), used by factorization="nv2" only (defaults keep "nv" bit for bit):
      offset=True  evaluates the field on the half-cell shifted grid x_j = (j + 1/2) P / G.  The
                   unshifted grid samples the mirror lines of a centred structure, where every
                   blurred gradient vanishes by symmetry, so N = 0 (pure Laurent) on whole lines;
                   in deep high-contrast trenches this costs 50-600 sigma (1D air trench in Si,
                   scripts/check_dram_optics.py).  The shifted grid is mirror symmetric as well.
      eta          soft-normalisation floor (default NV_ETA = 0.02, which keeps N well below the
                   projector n n^T inside lines/trenches; nv2 uses NV2_ETA << tr T so that N is
                   the normalised structure tensor, i.e. exactly Li's rule for lamellar layers)."""
    G = NV_GRID
    k = np.fft.fftfreq(G, 1.0 / G).astype(int)              # integer orders on the G grid
    C = _exact_staircase_coeffs(frac, k, k)                 # (Lp, G, G, M), [ky, kx]
    if offset:                                              # sample at (j + 1/2) P / G
        sh = np.exp(1j * np.pi * k / G)
        C = C * sh[None, :, None, None] * sh[None, None, :, None]
    kxp = (k / px)[None, None, :, None]                     # cycles per nm
    kyp = (k / py)[None, :, None, None]
    Lp = frac.shape[0]
    T = np.zeros((3, Lp, G, G))
    wsum = 0.0
    for sg, w in zip(NV_SIGMAS_NM, NV_WEIGHTS):
        filt = np.exp(-2 * (np.pi * sg) ** 2 * (kxp ** 2 + kyp ** 2)) * np.sqrt(2 * np.pi) * sg
        gx = np.real(np.fft.ifft2(C * filt * (2j * np.pi * kxp), axes=(1, 2))) * G * G
        gy = np.real(np.fft.ifft2(C * filt * (2j * np.pi * kyp), axes=(1, 2))) * G * G
        T[0] += 0.5 * w * (gx * gx).sum(-1)
        T[1] += 0.5 * w * (gx * gy).sum(-1)
        T[2] += 0.5 * w * (gy * gy).sum(-1)
        wsum += w
    T /= wsum
    Nf = T / (T[0] + T[2] + (NV_ETA if eta is None else eta))[None]   # (3, Lp, G, G)
    Fn = np.fft.fft2(Nf, axes=(2, 3)) / (G * G)
    if np.abs(dp).max() > G // 2 - 1 or np.abs(dq).max() > G // 2 - 1:
        raise ValueError("harmonics too high for NV_GRID")
    out = Fn[:, :, dq % G, dp % G]
    if offset:                                              # back to the cell origin
        out = out * np.exp(-1j * np.pi * (dp + dq) / G)[None, None]
    return np.moveaxis(out, 0, -1)                          # (Lp, N, N, 3)


# ----------------------------------------------------------------------------------------
# homogeneous-medium helpers (per order 2x2 blocks; arrays (..., N))
# ----------------------------------------------------------------------------------------
KZ_MIN = 1e-9      # |kz| floor in semi-infinite media (exact Rayleigh anomaly guard)


def _kz(eps, kx, ky, guard=False):
    """Physical branch of kz = sqrt(eps - kx^2 - ky^2): Im > 0, or Re > 0 when real.
    guard=True replaces |kz| < KZ_MIN (grazing order exactly at a Rayleigh anomaly in a
    lossless semi-infinite medium, where kz^-1 diverges) by i*KZ_MIN; the reflection stays
    finite and continuous (error ~ KZ_MIN)."""
    q = np.sqrt(eps - kx ** 2 - ky ** 2 + 0j)
    flip = (q.imag < 0) | ((q.imag == 0) & (q.real < 0))
    q = np.where(flip, -q, q)
    if guard:
        q = np.where(np.abs(q) < KZ_MIN, 1j * KZ_MIN, q)
    return q


def _blk(a11, a12, a21, a22):
    """Assemble (W, 2N, 2N) dense matrix from four (W, N) diagonals."""
    W, N = a11.shape
    out = np.zeros((W, 2 * N, 2 * N), np.complex128)
    i = np.arange(N)
    out[:, i, i] = a11
    out[:, i, N + i] = a12
    out[:, N + i, i] = a21
    out[:, N + i, N + i] = a22
    return out


def _inv2(a11, a12, a21, a22):
    det = a11 * a22 - a12 * a21
    return a22 / det, -a12 / det, -a21 / det, a11 / det


def _V_homog(eps, kx, ky, kz):
    """Admittance V = Q/kz (h = V e for a downward wave) per order: 4 diagonals."""
    return (-kx * ky / kz, (kx ** 2 - eps) / kz, (eps - ky ** 2) / kz, kx * ky / kz)


def _R_substrate(eps_sub, kx, ky):
    """Reflection matrix of a semi-infinite substrate in the reference basis."""
    kz = _kz(eps_sub[:, None], kx, ky, guard=True)
    v11, v12, v21, v22 = _V_homog(eps_sub[:, None], kx, ky, kz)
    # Y0 = [[0,-1],[1,0]];  R = (Y0 + V)^-1 (Y0 - V)
    i11, i12, i21, i22 = _inv2(v11, v12 - 1, v21 + 1, v22)
    b11, b12, b21, b22 = -v11, -1 - v12, 1 - v21, -v22
    return _blk(i11 * b11 + i12 * b21, i11 * b12 + i12 * b22,
                i21 * b11 + i22 * b21, i21 * b12 + i22 * b22), kz


def _sinc_c(x):
    """sin(x)/x for complex x."""
    small = np.abs(x) < 1e-6
    xs = np.where(small, 1.0, x)
    return np.where(small, 1 - x * x / 6, np.sin(xs) / xs)


# ----------------------------------------------------------------------------------------
# layer transfer matrices in the reference-wave basis
# ----------------------------------------------------------------------------------------
def _tw_uniform(eps_l, kx, ky, h):
    """Analytic Tw for a homogeneous layer of normalised thickness h (W,)."""
    e = eps_l[:, None]
    kz2 = e - kx ** 2 - ky ** 2
    kz = np.sqrt(kz2 + 0j)
    x = kz * h[:, None]
    C = np.cos(x)
    S = h[:, None] * _sinc_c(x)
    # P' = [[1-kx^2/e, -kxky/e], [-kxky/e, 1-ky^2/e]],  Q' = [[e-ky^2, kxky], [kxky, e-kx^2]]
    iS = 1j * S
    b = (iS * (1 - kx ** 2 / e), iS * (-kx * ky / e), iS * (-kx * ky / e), iS * (1 - ky ** 2 / e))
    c = (iS * (e - ky ** 2), iS * kx * ky, iS * kx * ky, iS * (e - kx ** 2))
    Tw11 = _blk(C + 0.5 * (b[0] + c[0]), 0.5 * (b[1] + c[1]), 0.5 * (b[2] + c[2]), C + 0.5 * (b[3] + c[3]))
    Tw22 = _blk(C - 0.5 * (b[0] + c[0]), -0.5 * (b[1] + c[1]), -0.5 * (b[2] + c[2]), C - 0.5 * (b[3] + c[3]))
    Tw12 = _blk(*(0.5 * (c[i] - b[i]) for i in range(4)))
    Tw21 = _blk(*(0.5 * (b[i] - c[i]) for i in range(4)))
    return np.concatenate([Tw12, Tw11], axis=-1), Tw21, Tw22


def _n_terms(s):
    n = 1
    while s ** n / factorial(2 * n) > SERIES_TOL and n < 40:
        n += 1
    return n


def _tw_patterned(E, Ei, kx, ky, k0d, Et=None, sector=None):
    """Reference-basis transfer blocks for a batch of patterned layers.

    E, Ei: (W, Lc, N, N); kx, ky: (W, N); k0d: (W, Lc) normalised thickness.
    Returns T1211 = [Tw12 | Tw11] (W, Lc, 2N, 4N), Tw21, Tw22 (W, Lc, 2N, 2N) and the
    repeat counts m (Lc,) (the layer is applied m times with thickness k0d/m).
    sector (optional, mirror-symmetry reduction): P', Q' are projected onto the symmetry
    sector before anything else, all outputs then have size Nr instead of 2N.
    """
    W, Lc, N, _ = E.shape
    if sector is not None:
        Pp, Qp = _reduced_PQ(E, Ei, Et, kx, ky, sector)
    else:
        kxa, kya = kx[:, None, :], ky[:, None, :]
        i = np.arange(N)
        # P' = P Y0 = [[I - Kx Ei Kx, -Kx Ei Ky], [-Ky Ei Kx, I - Ky Ei Ky]]
        Pp = np.empty((W, Lc, 2 * N, 2 * N), np.complex128)
        Eix = Ei * kxa[..., None, :]
        Eiy = Ei * kya[..., None, :]
        np.multiply(kxa[..., :, None], Eix, out=Pp[..., :N, :N])
        np.multiply(kxa[..., :, None], Eiy, out=Pp[..., :N, N:])
        np.multiply(kya[..., :, None], Eix, out=Pp[..., N:, :N])
        np.multiply(kya[..., :, None], Eiy, out=Pp[..., N:, N:])
        np.negative(Pp, out=Pp)
        Pp[..., i, i] += 1.0
        Pp[..., N + i, N + i] += 1.0
        # Q' = Y0^-1 Q = [[E - Ky^2, Kx Ky], [Kx Ky, E - Kx^2]]
        #   (anisotropic NV tensor: [[Exx - Ky^2, Kx Ky + Exy], [Kx Ky + Eyx, Eyy - Kx^2]])
        Qp = np.zeros((W, Lc, 2 * N, 2 * N), np.complex128)
        if Et is None:
            Qp[..., :N, :N] = E
            Qp[..., N:, N:] = E
        else:
            Qp[..., :N, :N] = Et[0]
            Qp[..., :N, N:] = Et[1]
            Qp[..., N:, :N] = Et[1]
            Qp[..., N:, N:] = Et[2]
        Qp[..., i, i] -= kya ** 2
        Qp[..., N + i, N + i] -= kxa ** 2
        Qp[..., i, N + i] += kxa * kya
        Qp[..., N + i, i] += kxa * kya
    N2 = Pp.shape[-1]
    A = Pp @ Qp
    # conservative inf-norm (|Re|+|Im| row sums)
    nrm = np.abs(A.view(np.float64)).sum(axis=-1).max(axis=-1)     # (W, Lc)
    s_full = nrm * k0d ** 2
    m = np.maximum(1, np.ceil(np.sqrt(s_full.max(axis=0) / S_MAX))).astype(int)  # (Lc,)
    h = k0d / m[None, :]                                        # (W, Lc)
    nt = _n_terms(float((nrm * h * h).max()))
    # powers of B = -A h^2 stored contiguously -> one real GEMM for all series
    Pw = np.empty((nt, W, Lc, N2, N2), np.complex128)
    np.multiply(A, (-(h * h))[..., None, None], out=Pw[0])
    del A
    for n in range(1, nt):
        np.matmul(Pw[n - 1], Pw[0], out=Pw[n])
    # rows: 0.5C+0.5I, 0.5C-0.5I, S/h, 2 S2/h^2  (constant (I) terms added separately)
    nn = np.arange(1, nt + 1)
    f2 = np.array([1.0 / factorial(2 * n) for n in nn])
    f3 = np.array([1.0 / factorial(2 * n + 1) for n in nn])
    f4 = np.array([1.0 / factorial(2 * n + 2) for n in nn])
    coef = np.stack([0.5 * f2, 0.5 * f2, f3, 2.0 * f4])
    ser = (coef @ Pw.reshape(nt, -1).view(np.float64)).view(np.complex128)
    del Pw
    Cp, Cm, Sh, S2h = ser.reshape(4, W, Lc, N2, N2)
    j = np.arange(N2)
    Cp[..., j, j] += 1.0        # 0.5*I + 0.5*I
    Sh[..., j, j] += 1.0        # S/h constant term
    S2h[..., j, j] += 1.0       # 2 * (1/2)
    # fold scalars:  Ph = (i h/2) P',  Qh = (i h/2) Q'
    sc = (0.5j * h)[..., None, None]
    Pp *= sc
    Qp *= sc
    X = Sh @ Pp                 # = b/2  = (i/2) S P'
    Y = Qp @ Sh                 # = c/2  = (i/2) Q' S
    Z = Qp @ (S2h @ Pp)         # = -(1/2) Q' S2 P'  =  dd/2 - I/2
    U = Cp + Z                  # (a + dd)/2
    Am = Cm - Z                 # (a - dd)/2
    Vp = X + Y                  # (b + c)/2
    Vm = X - Y                  # (b - c)/2
    T1211 = np.empty((W, Lc, N2, 2 * N2), np.complex128)
    np.subtract(Am, Vm, out=T1211[..., :N2])   # Tw12
    np.add(U, Vp, out=T1211[..., N2:])         # Tw11
    return T1211, Am + Vm, U - Vp, m


# ----------------------------------------------------------------------------------------
# mirror-symmetry reduction (opt-in, symmetry=True)
# ----------------------------------------------------------------------------------------
def _sym_sectors(p, q, mirror_x, mirror_y):
    """Orthonormal real bases of the mirror-symmetry sectors of the e-like (u, v) space
    (Ex, Ey Fourier vectors, index c*N + n).

    Mirror y (q -> -q, needs a y-symmetric structure and ky0 = 0): (S e)_x(n) = +e_x(pi n),
    (S e)_y(n) = -e_y(pi n) (E is a polar vector);  mirror x analogously with p -> -p and the
    sign on the x component.  P' = P Y0 and Q' = Y0^-1 Q (and therefore every reference-basis
    transfer matrix, R, the substrate/superstrate matrices) commute with S, so they are block
    diagonal in the joint eigen-sectors (lambda_x, lambda_y) = (+-1, +-1).  A sector basis vector
    is the group projection of a unit vector; it has 1, 2 or 4 non-zeros (stored as gather
    indices idx (Nr, K) and weights w (Nr, K), K = group order).
    Returns a list of dicts(idx, w, size)."""
    N = p.size
    lut = {(int(a), int(b)): n for n, (a, b) in enumerate(zip(p, q))}
    gens = [(0, 0)]
    if mirror_x:
        gens = gens + [(1, b) for _, b in gens]
    if mirror_y:
        gens = gens + [(a, 1) for a, _ in gens]
    K = len(gens)
    lams = [(lx, ly) for lx in ((1, -1) if mirror_x else (1,)) for ly in ((1, -1) if mirror_y else (1,))]
    sectors = []
    for lx, ly in lams:
        idx, w = [], []
        for c in (0, 1):
            seen = set()
            for n in range(N):
                if n in seen:
                    continue
                vec = {}
                orbit = set()
                for gx, gy in gens:
                    pp, qq = (-p[n] if gx else p[n]), (-q[n] if gy else q[n])
                    m = lut[(int(pp), int(qq))]
                    orbit.add(m)
                    sgn = 1.0
                    if gx:
                        sgn *= -1.0 if c == 0 else 1.0
                        sgn *= lx
                    if gy:
                        sgn *= -1.0 if c == 1 else 1.0
                        sgn *= ly
                    vec[c * N + m] = vec.get(c * N + m, 0.0) + sgn
                seen |= orbit
                vec = {k: v for k, v in vec.items() if abs(v) > 1e-12}
                if not vec:
                    continue
                nrm = np.sqrt(sum(v * v for v in vec.values()))
                ks = list(vec.keys())
                idx.append(ks + [ks[0]] * (K - len(ks)))
                w.append([vec[k] / nrm for k in ks] + [0.0] * (K - len(ks)))
        if idx:
            idx, w = np.array(idx), np.array(w)
            Ud = np.zeros((2 * N, len(idx)))
            for k_ in range(K):
                np.add.at(Ud, (idx[:, k_], np.arange(len(idx))), w[:, k_])
            sectors.append(dict(idx=idx, w=w, size=len(idx), lam=(lx, ly), oidx=idx % N,
                                comp=(idx[:, 0] >= N).astype(int), Ud=Ud))
    assert sum(sc["size"] for sc in sectors) == 2 * N
    return sectors


def _sym_project(Mx, sector):
    """U^T M U for (..., 2N, 2N) -> (..., Nr, Nr) by gathers (U has <= K non-zeros per column):
    first the rows (K gathers), then the columns (K gathers)."""
    idx, w = sector["idx"], sector["w"]
    K = idx.shape[1]
    rows = Mx[..., idx[:, 0], :] * w[:, 0, None]
    for a in range(1, K):
        if np.any(w[:, a]):
            rows += Mx[..., idx[:, a], :] * w[:, a, None]
    out = rows[..., idx[:, 0]] * w[:, 0]
    for b in range(1, K):
        if np.any(w[:, b]):
            out += rows[..., idx[:, b]] * w[:, b]
    return out


def _sym_vec(V, sector):
    """U^T V for (..., 2N, k) -> (..., Nr, k)."""
    idx, w = sector["idx"], sector["w"]
    return sum(V[..., idx[:, a], :] * w[:, a, None] for a in range(idx.shape[1]))


def _sym_rows(rows, sector, N2):
    """Rows `rows` of U (len(rows), Nr)."""
    U = np.zeros((N2, sector["size"]))
    for a in range(sector["idx"].shape[1]):
        np.add.at(U, (sector["idx"][:, a], np.arange(sector["size"])), sector["w"][:, a])
    return U[rows]


def _gproj(Mx, ia, wa, ib, wb):
    """Ua^T M Ub for M (W, L, N, N) with sparse Ua, Ub given as gather indices i (R, K) and
    weights w (W, R, K)  ->  (W, L, Ra, Rb)."""
    rows = None
    for s_ in range(ia.shape[1]):
        t = Mx[..., ia[:, s_], :] * wa[:, None, :, s_, None]
        rows = t if rows is None else rows + t
    out = None
    for t_ in range(ib.shape[1]):
        t = rows[..., ib[:, t_]] * wb[:, None, None, :, t_]
        out = t if out is None else out + t
    return out


def _reduced_PQ(E, Ei, Et, kx, ky, sector):
    """Sector-reduced P' = U^T P Y0 U and Q' = U^T Y0^-1 Q U built directly from the N x N
    blocks (no 2N x 2N intermediates).  Every sector column is a pure x or pure y field
    combination of one mirror orbit (columns ordered x first).
      P'_r = I - H^T Ei H,  H = [Kx Ux | Ky Uy]
      Q'_r = [[Ux^T Exx Ux, Ux^T Exy Uy], [Uy^T Exy Ux, Uy^T Eyy Uy]]
             + [[-Ux^T Ky^2 Ux, Ux^T KxKy Uy], [Uy^T KxKy Ux, -Uy^T Kx^2 Uy]]"""
    W, Lc, N, _ = E.shape
    oi, w, comp = sector["oidx"], sector["w"], sector["comp"]
    nrx = int(np.sum(comp == 0))
    Nr = oi.shape[0]
    kfac = np.where(comp[None, :, None] == 0, kx[:, oi], ky[:, oi])       # (W, Nr, K)
    Hw = w[None] * kfac
    Pp = -_gproj(Ei, oi, Hw, oi, Hw)
    j = np.arange(Nr)
    Pp[..., j, j] += 1.0
    xi, yi = oi[:nrx], oi[nrx:]
    wx = np.broadcast_to(w[None, :nrx], (W, nrx, w.shape[1]))
    wy = np.broadcast_to(w[None, nrx:], (W, Nr - nrx, w.shape[1]))
    Exx, Exy, Eyy = (E, None, E) if Et is None else Et
    Qp = np.empty((W, Lc, Nr, Nr), np.complex128)
    Qp[..., :nrx, :nrx] = _gproj(Exx, xi, wx, xi, wx)
    Qp[..., nrx:, nrx:] = _gproj(Eyy, yi, wy, yi, wy)
    if Exy is None:
        Qp[..., :nrx, nrx:] = 0.0
        Qp[..., nrx:, :nrx] = 0.0
    else:
        Qp[..., :nrx, nrx:] = _gproj(Exy, xi, wx, yi, wy)
        Qp[..., nrx:, :nrx] = _gproj(Exy, yi, wy, xi, wx)
    # diagonal (per-order) k terms D = [[-Ky^2, KxKy], [KxKy, -Kx^2]]:  M = D U (elementwise on the
    # dense U), then U^T M by row gathers
    Ud = sector["Ud"]                                                      # (2N, Nr)
    Ux, Uy = Ud[:N], Ud[N:]
    kxy = (kx * ky)[..., None]
    Mx = np.concatenate([-(ky ** 2)[..., None] * Ux + kxy * Uy, kxy * Ux - (kx ** 2)[..., None] * Uy], axis=1)
    idx = sector["idx"]
    D = Mx[:, idx[:, 0], :] * w[None, :, 0, None]
    for k_ in range(1, idx.shape[1]):
        D += Mx[:, idx[:, k_], :] * w[None, :, k_, None]
    Qp += D[:, None]
    return Pp, Qp


# ----------------------------------------------------------------------------------------
# core solver
# ----------------------------------------------------------------------------------------
class _Problem:
    """Wavelength-dependent, angle-independent preprocessing shared by several incidences."""

    def __init__(self, wl_nm, frac_layers, thick_nm, eps_mat, eps_sup, eps_sub, px, py,
                 harmonics, uniform_fast_path=True, factorization="nv", symmetry=False):
        self.wl = np.atleast_1d(np.asarray(wl_nm, dtype=np.float64))
        self.mirror = (False, False)
        if symmetry:
            fl = np.asarray(frac_layers, dtype=np.float64)
            self.mirror = (bool(np.allclose(fl, fl[:, :, ::-1], rtol=0, atol=1e-12)),
                           bool(np.allclose(fl, fl[:, ::-1, :], rtol=0, atol=1e-12)))
        W = self.wl.size
        self.eps_mat = np.asarray(eps_mat, dtype=np.complex128).reshape(W, -1)
        self.eps_sup = np.broadcast_to(np.asarray(eps_sup, dtype=np.complex128), (W,)).copy()
        self.eps_sub = np.broadcast_to(np.asarray(eps_sub, dtype=np.complex128), (W,)).copy()
        if np.any(np.abs(self.eps_sup.imag) > 1e-12) or np.any(self.eps_sup.real <= 0):
            raise ValueError("superstrate must be lossless")
        self.px, self.py = float(px), float(py)
        self.harmonics = harmonics
        layers, conv, (self.p, self.q), aux = _prepare(frac_layers, thick_nm, harmonics,
                                                 uniform_fast_path=uniform_fast_path)
        self.N = self.p.size
        self.n0 = int(np.flatnonzero((self.p == 0) & (self.q == 0))[0])
        # uniform layer permittivities; drop layers equal to super/substrate at the ends
        for lay in layers:
            if lay["kind"] == "u":
                lay["eps"] = self.eps_mat @ lay["comp"]
        self.d_top_dropped = 0.0
        while layers and layers[0]["kind"] == "u" and np.allclose(layers[0]["eps"], self.eps_sup,
                                                                  rtol=0, atol=1e-12):
            self.d_top_dropped += layers.pop(0)["d"]
        while layers and layers[-1]["kind"] == "u" and np.allclose(layers[-1]["eps"], self.eps_sub,
                                                                   rtol=0, atol=1e-12):
            layers.pop()
        self.layers = layers
        used = sorted({lay["idx"] for lay in layers if lay["kind"] == "p"})
        remap = {old: new for new, old in enumerate(used)}
        for lay in layers:
            if lay["kind"] == "p":
                lay["idx"] = remap[lay["idx"]]
        conv = conv[used]
        # E = sum_m eps_m [[f_m]]  -> (W, Lp, N, N);  Ei = E^-1 (Laurent)
        if len(used):
            self.E = np.einsum("wm,lmij->wlij", self.eps_mat, conv, optimize=True)
            self.Ei = np.linalg.inv(self.E)
        else:
            self.E = self.Ei = None
        self.Lp = len(used)
        self.Et = None
        if factorization in ("nv", "nv2") and self.Lp:
            # normal-vector method (Schuster et al., JOSA A 24, 2880 (2007)):
            #   eps_par = [[eps]] (Laurent, parallel/Wiener-arithmetic mixing of partial voxels)
            #   eps_perp = [[1/eps]]^-1 with [[1/eps]] = sum_m eps_m^-1 [[f_m]] (series mixing)
            #   E_ij = [[eps]] - sym(Delta [[n_i n_j]]),  Delta = [[eps]] - [[1/eps]]^-1
            dp = self.p[:, None] - self.p[None, :]
            dq = self.q[:, None] - self.q[None, :]
            if factorization == "nv":
                Nc = _normal_tensor_coeffs(aux["frac"][used], self.px, self.py, dq, dp)  # (Lp,N,N,3)
            else:   # "nv2" (v3.0, opt-in): offset-grid normal field, eta = NV2_ETA
                Nc = _normal_tensor_coeffs(aux["frac"][used], self.px, self.py, dq, dp,
                                           eta=NV2_ETA, offset=True)
            inv_eps = 1.0 / self.eps_mat
            # symmetrised product keeps the tensor Hermitian for lossless media (energy
            # conservation); the plain Delta @ N product violates it at the 1e-3 level.
            # v3.0 (DRAM): [[1/eps]], Delta and the tensor are evaluated in blocks of layers
            # (peak memory ~9 -> ~5 (W, Lp, N, N) arrays; deep stacks at N >= 49 otherwise need
            # ~1 GB per process).  Every operation is per matrix / per layer (einsum over the
            # material axis, inv, matmul, elementwise); verified bit for bit identical to the
            # former all-layer evaluation (contact hole, GAA, DRAM prototypes).
            Exx, Exy, Eyy = (np.empty_like(self.E) for _ in range(3))
            W_, N_ = self.E.shape[0], self.E.shape[-1]
            blk = max(1, int(NV_BLOCK_BYTES // (W_ * N_ * N_ * 16)))
            for l0 in range(0, self.Lp, blk):
                sl = slice(l0, l0 + blk)
                Eb = self.E[:, sl]
                Einv = np.einsum("wm,lmij->wlij", inv_eps, conv[sl], optimize=True)
                Delta = Eb - np.linalg.inv(Einv)
                for k, dst in enumerate((Exx, Exy, Eyy)):
                    Nk = Nc[None, sl, ..., k]
                    DN = Delta @ Nk
                    Dk = 0.5 * (DN + Nk @ Delta)
                    if k == 1:
                        np.negative(Dk, out=dst[:, sl])
                    else:
                        np.subtract(Eb, Dk, out=dst[:, sl])
                del Einv, Delta, DN, Dk
            self.Et = (Exx, Exy, Eyy)                                 # Exx, Exy(=Eyx), Eyy
        elif factorization not in ("laurent", "nv", "nv2"):
            raise ValueError("factorization must be 'laurent', 'nv' or 'nv2'")

    # ------------------------------------------------------------------------------------
    def _k(self, theta_deg, phi_deg):
        n_sup = np.sqrt(self.eps_sup.real)
        th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
        kx0 = n_sup * np.sin(th) * np.cos(ph)
        ky0 = n_sup * np.sin(th) * np.sin(ph)
        kx = kx0[:, None] + self.p[None, :] * (self.wl / self.px)[:, None]
        ky = ky0[:, None] + self.q[None, :] * (self.wl / self.py)[:, None]
        return kx, ky

    def _layer_steps(self, kx, ky, sector=None):
        """Yield ([Tw12|Tw11], Tw21, Tw22, m) from the bottom layer to the top layer."""
        W, N = self.wl.size, self.N
        k0 = 2 * np.pi / self.wl
        per_layer = W * (2 * N) ** 2 * 16
        chunk = max(1, int(MEM_BUDGET // per_layer))
        cache = {}
        pat_order = [lay["idx"] for lay in reversed(self.layers) if lay["kind"] == "p"]
        pos = 0
        for lay in reversed(self.layers):
            if lay["kind"] == "u":
                h_full = k0 * lay["d"]
                kz = _kz(lay["eps"][:, None], kx, ky)
                growth = np.max(np.abs(kz.imag) * h_full[:, None])
                m = max(1, int(np.ceil(growth / 1.5)))
                tw = _tw_uniform(lay["eps"], kx, ky, h_full / m)
                if sector is not None:
                    n2 = tw[1].shape[-1]
                    tw = (np.concatenate([_sym_project(tw[0][..., :n2], sector),
                                          _sym_project(tw[0][..., n2:], sector)], axis=-1),
                          _sym_project(tw[1], sector), _sym_project(tw[2], sector))
                yield (*tw, m)
            else:
                j = lay["idx"]
                if j not in cache:
                    cache.clear()
                    ids = pat_order[pos:pos + chunk]
                    dvec = np.array([self.layers_d_by_idx[i] for i in ids])
                    Et = None if self.Et is None else tuple(e[:, ids] for e in self.Et)
                    res = _tw_patterned(self.E[:, ids], self.Ei[:, ids], kx, ky,
                                        k0[:, None] * dvec[None, :], Et, sector)
                    for c_, i in enumerate(ids):
                        cache[i] = tuple(r[:, c_] for r in res[:3]) + (int(res[3][c_]),)
                pos += 1
                yield cache[j]

    @property
    def layers_d_by_idx(self):
        return {lay["idx"]: lay["d"] for lay in self.layers if lay["kind"] == "p"}

    def solve(self, theta_deg, phi_deg, keep=False, sector=None):
        """Returns dict with superstrate reflection data for one incidence."""
        W, N = self.wl.size, self.N
        kx, ky = self._k(theta_deg, phi_deg)
        R, kz_sub = _R_substrate(self.eps_sub, kx, ky)
        if sector is not None:
            R = _sym_project(R, sector)
        n2 = R.shape[-1]
        R_sub = R
        steps = []
        for T12_11, Tw21, Tw22, m in self._layer_steps(kx, ky, sector):
            for _ in range(m):
                RT = R @ T12_11
                R = np.linalg.solve(Tw22 - RT[..., :n2], RT[..., n2:] - Tw21)
                if keep:
                    steps.append((T12_11, R))
        # superstrate: a = 0.5[(I+R) + Z(I-R)] u, b = 0.5[(I+R) - Z(I-R)] u, Z = V_s^-1 Y0 = P'_s/kz
        es = self.eps_sup[:, None]
        kz0 = _kz(es, kx, ky, guard=True)
        z11 = (1 - kx ** 2 / es) / kz0
        z12 = (-kx * ky / es) / kz0
        z22 = (1 - ky ** 2 / es) / kz0
        Z = _blk(z11, z12, z12, z22)
        if sector is not None:
            Z = _sym_project(Z, sector)
        I2 = np.eye(n2)
        IpR, ImR = I2 + R, I2 - R
        ZImR = Z @ ImR
        a_mat = 0.5 * (IpR + ZImR)
        b_mat = 0.5 * (IpR - ZImR)
        return dict(kx=kx, ky=ky, kz0=kz0, kz_sub=kz_sub, a_mat=a_mat, b_mat=b_mat,
                    R_top=R, R_sub=R_sub, steps=steps)

    def _sectors(self, theta_deg, phi_deg):
        """Symmetry sectors usable for this incidence (None = full problem)."""
        mx, my = self.mirror
        if not (mx or my):
            return None
        th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
        mx = mx and abs(np.sin(th) * np.cos(ph)) < 1e-14     # kx0 = 0 needed for the x mirror
        my = my and abs(np.sin(th) * np.sin(ph)) < 1e-14     # ky0 = 0 needed for the y mirror
        if not (mx or my):
            return None
        key = (mx, my)
        cache = self.__dict__.setdefault("_sector_cache", {})
        if key not in cache:
            cache[key] = _sym_sectors(self.p, self.q, mx, my)
        return cache[key]

    def jones(self, theta_deg, phi_deg):
        W, N, n0 = self.wl.size, self.N, self.n0
        E0 = np.zeros((W, 2 * N, 2), np.complex128)
        E0[:, n0, 0] = 1.0
        E0[:, N + n0, 1] = 1.0
        sectors = self._sectors(theta_deg, phi_deg)
        if sectors is None:
            sol = self.solve(theta_deg, phi_deg)
            x = np.linalg.solve(sol["a_mat"], E0)
            refl = sol["b_mat"] @ x
            Rt0 = refl[:, [n0, N + n0], :]              # (W, 2, 2): tangential (Ex,Ey) map
        else:
            # mirror-symmetric structure: solve only the sectors excited by the zero-order
            # incident x/y fields (2 of 4 at normal incidence, 2 of 2 for phi = 0 oblique)
            Rt0 = np.zeros((W, 2, 2), np.complex128)
            for sc in sectors:
                E0r = _sym_vec(E0, sc)
                if not np.any(E0r):
                    continue
                sol = self.solve(theta_deg, phi_deg, sector=sc)
                refl = sol["b_mat"] @ np.linalg.solve(sol["a_mat"], E0r)
                Rt0 = Rt0 + _sym_rows([n0, N + n0], sc, 2 * N)[None] @ refl
        J = _tangential_to_jones(Rt0, theta_deg, phi_deg)
        kz00 = np.real(sol["kz0"][:, n0])
        if self.d_top_dropped:
            J = J * np.exp(2j * (2 * np.pi / self.wl) * kz00 * self.d_top_dropped)[:, None, None]
        return J


def _pol_vectors(theta_deg, phi_deg):
    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    s_t = np.array([-np.sin(ph), np.cos(ph)])
    q_t = np.array([np.cos(ph), np.sin(ph)])
    p_in_t = -np.cos(th) * q_t            # tangential part of p_incident
    return s_t, q_t, p_in_t, np.cos(th)


def _tangential_to_jones(Rt0, theta_deg, phi_deg):
    s_t, q_t, p_in_t, cth = _pol_vectors(theta_deg, phi_deg)
    Ein = np.stack([s_t, p_in_t], axis=1)              # columns: incident s, p
    Pout = np.stack([s_t, q_t / cth], axis=0)          # rows: project onto s, p_reflected
    return Pout[None] @ Rt0 @ Ein[None]


def _flux(e, h):
    """Downward Poynting flux of tangential fields (W, N) pairs: Re(ex hy* - ey hx*)."""
    ex, ey = e
    hx, hy = h
    return np.real(ex * np.conj(hy) - ey * np.conj(hx))


# ----------------------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------------------
def reflect_zero_order(wl_nm, frac_layers, thick_nm, eps_mat, eps_sup, eps_sub, px, py,
                       theta_deg, phi_deg, harmonics=(2, 2), uniform_fast_path=True,
                       factorization="nv", symmetry=False):
    """Zero-order Jones reflection matrix (W, 2, 2) = [[r_ss, r_sp], [r_ps, r_pp]].

    wl_nm (W,), frac_layers (L, ny, nx, n_mat) top -> bottom, thick_nm (L,) or scalar,
    eps_mat (W, n_mat), eps_sup / eps_sub (W,) or scalar, px, py periods [nm],
    theta_deg / phi_deg incidence (superstrate), harmonics (Mx, My) with nx >= 4Mx+1,
    ny >= 4My+1.  factorization: "nv" (default, normal-vector method, fast convergence),
    "nv2" (opt-in v3.0: offset-grid normal field, = Li's rule for lamellar layers) or
    "laurent" (plain convolution matrix).  uniform_fast_path=False forces the series engine on uniform layers (tests).
    For several incidences on the same structure use reflect_zero_order_multi (shares the
    FFT / convolution matrices / E^-1).
    symmetry=True (opt-in, v2.0 GAA): if the voxel map is mirror symmetric about the cell centre
    in x and/or y (checked to 1e-12) and the incidence keeps that mirror (kx0 = 0 / ky0 = 0),
    the problem is solved in the mirror-symmetry sectors (block-diagonalisation, exact up to
    round-off; ~4x faster at 65 deg / phi = 0, ~10-30x at normal incidence).  Default False
    keeps the original code path bit for bit.
    """
    prob = _Problem(wl_nm, frac_layers, thick_nm, eps_mat, eps_sup, eps_sub, px, py,
                    harmonics, uniform_fast_path, factorization, symmetry)
    return prob.jones(theta_deg, phi_deg)


def reflect_zero_order_multi(wl_nm, frac_layers, thick_nm, eps_mat, eps_sup, eps_sub, px, py,
                             angles=((0.0, 0.0), (65.0, 0.0)), harmonics=(2, 2),
                             uniform_fast_path=True, factorization="nv", symmetry=False):
    """Same as reflect_zero_order for several (theta, phi) pairs sharing the
    angle-independent preprocessing (FFT, convolution matrices, E^-1). -> (n_angles, W, 2, 2).
    symmetry: see reflect_zero_order."""
    prob = _Problem(wl_nm, frac_layers, thick_nm, eps_mat, eps_sup, eps_sub, px, py,
                    harmonics, uniform_fast_path, factorization, symmetry)
    return np.stack([prob.jones(t, f) for t, f in angles], axis=0)


def reflect_orders(wl_nm, frac_layers, thick_nm, eps_mat, eps_sup, eps_sub, px, py,
                   theta_deg, phi_deg, harmonics=(2, 2), pol="s", uniform_fast_path=True,
                   factorization="nv"):
    """Diffraction efficiencies for an incident polarisation (energy-conservation checks).

    pol: "s", "p" or (a_s, a_p) complex amplitudes.
    Returns dict(R (W,), T (W,), R_orders (W, N), T_orders (W, N), orders (N, 2) [p, q]).
    R = sum of reflected propagating-order efficiencies (superstrate), T = flux transmitted
    into the substrate (for an absorbing substrate: flux crossing the substrate interface).
    """
    prob = _Problem(wl_nm, frac_layers, thick_nm, eps_mat, eps_sup, eps_sub, px, py,
                    harmonics, uniform_fast_path, factorization)
    sol = prob.solve(theta_deg, phi_deg, keep=True)
    W, N, n0 = prob.wl.size, prob.N, prob.n0
    if isinstance(pol, str):
        amp = {"s": (1.0, 0.0), "p": (0.0, 1.0)}[pol]
    else:
        amp = pol
    s_t, q_t, p_in_t, _ = _pol_vectors(theta_deg, phi_deg)
    e_in_t = amp[0] * s_t + amp[1] * p_in_t
    e_inc = np.zeros((W, 2 * N), np.complex128)
    e_inc[:, n0] = e_in_t[0]
    e_inc[:, N + n0] = e_in_t[1]
    kx, ky = sol["kx"], sol["ky"]
    # incident and reflected fluxes in the superstrate (h = +-V e)
    es = prob.eps_sup[:, None]

    def hv(e, eps_, kz):
        v11, v12, v21, v22 = _V_homog(eps_, kx, ky, kz)
        ex, ey = e[:, :N], e[:, N:]
        return (ex, ey), (v11 * ex + v12 * ey, v21 * ex + v22 * ey)

    e, h = hv(e_inc, es, sol["kz0"])
    P_inc = _flux(e, h).sum(axis=1)
    u = np.linalg.solve(sol["a_mat"], e_inc[..., None])          # reference amplitude at top
    e_ref = (sol["b_mat"] @ u)[..., 0]
    e, h = hv(e_ref, es, sol["kz0"])
    R_ord = _flux(e, h) / P_inc[:, None]                         # upward flux of h=-Ve wave
    # propagate the downward reference amplitude to the substrate
    N2 = 2 * N
    for T12_11, R_top in reversed(sol["steps"]):
        u = T12_11[..., N2:] @ u + T12_11[..., :N2] @ (R_top @ u)
    I2 = np.eye(2 * N)
    e_t = ((I2 + sol["R_sub"]) @ u)[..., 0]
    e, h = hv(e_t, prob.eps_sub[:, None], sol["kz_sub"])
    T_ord = _flux(e, h) / P_inc[:, None]
    return dict(R=R_ord.sum(1), T=T_ord.sum(1), R_orders=R_ord, T_orders=T_ord,
                orders=np.stack([prob.p, prob.q], axis=1))
