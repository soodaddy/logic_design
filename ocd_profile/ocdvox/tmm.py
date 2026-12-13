"""Thin-film transfer-matrix (Airy recursion) reference for isotropic layered stacks.

Conventions (SPEC section 3):
  * time dependence exp(-i w t), N = n + i k (k >= 0); a wave travelling down by depth d
    accumulates exp(+i * 2 pi/lambda * N cos(theta) * d), which decays for k > 0;
  * Fujiwara Fresnel coefficients
        r_s = (n_i cos t_i - n_t cos t_t) / (n_i cos t_i + n_t cos t_t)
        r_p = (n_t cos t_i - n_i cos t_t) / (n_t cos t_i + n_i cos t_t)
    so that r_p = -r_s at normal incidence and Delta ~ 180 deg below Brewster's angle;
  * the reflection phase is referenced to the top surface of the first layer.
Complex angles: N_j cos(theta_j) = sqrt(N_j^2 - (n_sup sin theta)^2) with Im >= 0
(Re >= 0 when the root is real) - the physical (decaying / outgoing) branch.
"""
from __future__ import annotations

import numpy as np


def _kz(n, beta):
    """N cos(theta) on the physical branch (Im>=0, Re>=0 if real)."""
    q = np.sqrt(np.asarray(n, dtype=np.complex128) ** 2 - beta ** 2)
    flip = (q.imag < 0) | ((q.imag == 0) & (q.real < 0))
    return np.where(flip, -q, q)


def _prep(wl_nm, n_layers, d_nm, n_sup, n_sub):
    wl = np.atleast_1d(np.asarray(wl_nm, dtype=np.float64))
    W = wl.size
    n_layers = np.asarray(n_layers, dtype=np.complex128)
    if n_layers.size == 0:
        n_layers = np.zeros((W, 0), np.complex128)
    if n_layers.ndim == 1:
        n_layers = np.broadcast_to(n_layers[None, :], (W, n_layers.size))
    d = np.atleast_1d(np.asarray(d_nm, dtype=np.float64))
    n_sup = np.broadcast_to(np.asarray(n_sup, dtype=np.complex128), (W,))
    n_sub = np.broadcast_to(np.asarray(n_sub, dtype=np.complex128), (W,))
    return wl, n_layers, d, n_sup, n_sub


def _fresnel(ni, qi, nt, qt):
    """Interface coefficients (Fujiwara) from n and q = n cos(theta). Returns rs, rp, ts, tp."""
    # n cos  ->  cos = q/n
    ci, ct = qi / ni, qt / nt
    rs = (qi - qt) / (qi + qt)
    rp = (nt * ci - ni * ct) / (nt * ci + ni * ct)
    ts = 2 * qi / (qi + qt)
    tp = 2 * ni * ci / (nt * ci + ni * ct)
    return rs, rp, ts, tp


def _tmm(wl_nm, n_layers, d_nm, n_sup, n_sub, theta_deg):
    wl, nl, d, n0, ns = _prep(wl_nm, n_layers, d_nm, n_sup, n_sub)
    if np.any(np.abs(n0.imag) > 1e-12):
        raise ValueError("superstrate must be lossless")
    beta = n0.real * np.sin(np.deg2rad(theta_deg))  # conserved tangential index
    ns_all = [n0] + [nl[:, j] for j in range(nl.shape[1])] + [ns]
    qs = [_kz(n, beta) for n in ns_all]
    k0 = 2 * np.pi / wl
    L = nl.shape[1]
    # start at the last interface (layer L -> substrate), recurse upward
    rs, rp, ts, tp = _fresnel(ns_all[L], qs[L], ns_all[L + 1], qs[L + 1])
    for j in range(L, 0, -1):  # layer j occupies index j in ns_all
        ph = np.exp(1j * k0 * qs[j] * d[j - 1])
        ph2 = ph * ph
        r1s, r1p, t1s, t1p = _fresnel(ns_all[j - 1], qs[j - 1], ns_all[j], qs[j])
        den_s = 1 + r1s * rs * ph2
        den_p = 1 + r1p * rp * ph2
        ts = t1s * ts * ph / den_s
        tp = t1p * tp * ph / den_p
        rs = (r1s + rs * ph2) / den_s
        rp = (r1p + rp * ph2) / den_p
    return rs, rp, ts, tp, (n0, qs[0], ns, qs[-1])


def tmm_r(wl_nm, n_layers, d_nm, n_sup, n_sub, theta_deg):
    """Complex Fresnel reflection (r_s, r_p), each (W,), of a stack (top -> bottom).

    n_layers: (W, L) complex refractive indices (N = n + ik), d_nm: (L,) thicknesses,
    n_sup / n_sub: (W,) (or scalar) super/substrate indices, theta_deg: incidence angle.
    """
    rs, rp, *_ = _tmm(wl_nm, n_layers, d_nm, n_sup, n_sub, theta_deg)
    return rs, rp


def tmm_RT(wl_nm, n_layers, d_nm, n_sup, n_sub, theta_deg):
    """Power reflectance/transmittance dict(Rs, Rp, Ts, Tp) for energy checks.

    T uses the Poynting flux ratio: Ts = Re(q_sub)/Re(q_sup)|ts|^2,
    Tp = Re(conj(N_sub) cos t_sub)/Re(conj(n_sup) cos t_sup) |tp|^2 (Fujiwara E-field t_p).
    For an absorbing substrate T is the flux entering the substrate.
    """
    rs, rp, ts, tp, (n0, q0, ns, qs) = _tmm(wl_nm, n_layers, d_nm, n_sup, n_sub, theta_deg)
    c0, cs = q0 / n0, qs / ns
    Ts = (qs.real / q0.real) * np.abs(ts) ** 2
    Tp = (np.real(np.conj(ns) * cs) / np.real(np.conj(n0) * c0)) * np.abs(tp) ** 2
    return dict(Rs=np.abs(rs) ** 2, Rp=np.abs(rp) ** 2, Ts=Ts, Tp=Tp, rs=rs, rp=rp, ts=ts, tp=tp)


def psi_delta(rs, rp):
    """Ellipsometric (Psi, Delta) in degrees from rho = r_p / r_s = tan(Psi) exp(i Delta).
    Delta in [0, 360)."""
    rho = rp / rs
    return (np.rad2deg(np.arctan(np.abs(rho))), np.mod(np.rad2deg(np.angle(rho)), 360.0))


def ncs(rs, rp):
    """N = cos 2Psi, C = sin 2Psi cos Delta, S = sin 2Psi sin Delta from rho = r_p / r_s."""
    rho = rp / rs
    a = np.abs(rho) ** 2
    N = (1 - a) / (1 + a)
    C = 2 * np.real(rho) / (1 + a)
    S = 2 * np.imag(rho) / (1 + a)
    return N, C, S
