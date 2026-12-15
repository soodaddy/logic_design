"""Optical constants (complex permittivity) of the demo materials.

Conventions (SPEC section 3): time dependence exp(-i*omega*t), complex refractive index
N = n + i*k with k >= 0, permittivity eps = N**2 (so Im(eps) >= 0 for absorbing media).

Sources
-------
Si (crystalline, 300 K)
    * 250-1450 nm (used: 250-910 nm): M. A. Green, "Self-consistent optical parameters of
      intrinsic silicon at 300 K including temperature coefficients",
      Sol. Energy Mater. Sol. Cells 92, 1305-1310 (2008), doi:10.1016/j.solmat.2008.06.009
      (10 nm table; k is band-to-band absorption).
    * < 250 nm (only 206-243 nm points, needed for the 240-250 nm margin):
      D. E. Aspnes and A. A. Studna, Phys. Rev. B 27, 985 (1983), doi:10.1103/PhysRevB.27.985.
    Both tables taken from the public-domain refractiveindex.info database
    (database/data/main/Si/nk/Green-2008.yml and Aspnes.yml).
    Interpolation: PCHIP (shape preserving, C1) on n and k separately versus photon energy
    E = 1239.84193/lambda_nm [eV]; no overshoot at the sharp E1 (3.4 eV) / E2 (4.3 eV) features.
    Representative points (Green 2008): 633 nm n=3.874 k=0.0161; E1 region 370 nm n=6.89 k=2.17;
    E2 peak ~285 nm k~5.3. (Aspnes & Studna 632.8 nm: n=3.882, k=0.019 - Green's k is
    slightly lower because it excludes free-carrier / surface effects.)
SiO2 (fused silica, 20 C)
    I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965), 3-term Sellmeier, valid 0.21-3.71 um, k = 0.
Si3N4 (LPCVD-like stoichiometric nitride)
    H. R. Philipp, J. Electrochem. Soc. 120, 295 (1973), as fitted by T. Baak, Appl. Opt. 21,
    1069 (1982):  n^2 - 1 = 2.8939 lambda^2 / (lambda^2 - 0.13967^2)  (lambda in um),
    valid 0.207-1.24 um, k = 0 (absorption edge of Si3N4 is < ~250 nm; weak UV absorption
    neglected - documented simplification).  Philipp is used instead of Luke et al. 2015
    because Luke's fit is only valid above 310 nm.
air
    eps = 1.

GAA extension (SPEC v2.0) - additional materials, 250-850 nm (names accepted by eps / eps_table / nk)
-----------------------------------------------------------------------------------------------
The original four (MATERIALS, values and order) are unchanged.  New names (EXTRA_MATERIALS):

SiGe   (Si0.70Ge0.30, relaxed; "SiGeNN" = Ge NN %, 15 <= NN <= 35, e.g. "SiGe25")
    G. E. Jellison Jr., T. E. Haynes, H. H. Burke, "Optical functions of silicon-germanium alloys
    determined using spectroscopic ellipsometry", Opt. Mater. 2, 105-117 (1993),
    doi:10.1016/0925-3467(93)90035-Y  (tables Si_xGe_1-x x = 0.65 and 0.85, 240-840 nm, via the
    public-domain refractiveindex.info database, other/semiconductor alloys/Si-Ge/Jellison-65/-85).
    Composition interpolation by critical-point alignment (not plain eps averaging, which would
    produce a double E1 peak): piecewise-linear energy maps with anchors (870 nm, E1, E2, 240 nm),
    E1 = eps1 maximum (2.88 eV for Ge 35 %, 3.20 eV for Ge 15 %), E2 = eps2 maximum (~4.25 eV);
    anchors interpolated linearly in x_Ge, eps = (1-w) eps_A(map_A(E)) + w eps_B(map_B(E)).
    840-850 nm: linear extrapolation in E of n and k (LSQ over the 6 lowest-energy points, k >= 0).
    Simplification: relaxed alloy - pseudomorphic strain on Si shifts E1 by ~0.05 eV (ignored).
    Si0.7Ge0.3: 633 nm n = 4.10, k = 0.04; E1 ~2.96 eV (eps1 peak).
polySi (undoped LPCVD/annealed poly-Si)
    Bruggeman effective-medium mixture c-Si 0.85 / a-Si 0.10 / void 0.05 (POLYSI_FRACTIONS), the
    standard SE model of LPCVD poly-Si: P. Petrik et al., J. Appl. Phys. 87, 1734 (2000),
    doi:10.1063/1.372085 (c-Si/a-Si/void Bruggeman; fractions depend on deposition/anneal - the
    values here are a representative large-grain annealed film; Jellison et al., APL 62, 3348 (1993),
    doi:10.1063/1.109067 note that fine-grain films need their own reference).  In practice the
    poly-Si n,k is fitted on a blanket film; treat this as a nominal model.
    c-Si = Green 2008 (above); a-Si = Pierce & Spicer, Phys. Rev. B 5, 3017 (1972),
    doi:10.1103/PhysRevB.5.3017 (Palik tabulation, "aSi" below).  633 nm: n = 3.82, k = 0.06.
aSi    (evaporated amorphous Si, Pierce & Spicer 1972 as above; PCHIP in energy).  633 nm n=4.21 k=0.42.
TiN    (ALD TiN, as deposited, 105 nm film on Si)
    E. Shkondin, T. Repaen, O. Takayama, A. V. Lavrinenko, "High aspect ratio titanium nitride trench
    structures as plasmonic biosensor", Opt. Mater. Express 7, 4171 (2017), doi:10.1364/OME.7.004171
    (refractiveindex.info main/TiN/Shkondin, subsampled to ~6 nm, PCHIP in energy, max deviation
    from the full table 0.012 in n, 0.009 in k).  eps1 crosses zero at ~680 nm (ALD TiN is less
    metallic than bulk/sputtered TiN: Pflueger et al., PRB 30, 1155 (1984) crosses at ~470 nm; for
    a few-nm work-function-metal TiN the ALD film is the closer proxy).
    633 nm: n = 1.61, k = 1.28 (eps = 0.95 + 4.15i); 850 nm: eps = -5.1 + 7.9i.
W      (bulk tungsten) Lorentz-Drude model of A. D. Rakic, A. B. Djurisic, J. M. Elazar,
    M. L. Majewski, Appl. Opt. 37, 5271 (1998), doi:10.1364/AO.37.005271 (Table: wp = 13.22 eV,
    f0 = 0.206, G0 = 0.064; (f, G, w0) = (0.054, 0.530, 1.004), (0.166, 1.281, 1.917),
    (0.706, 3.332, 3.580), (2.590, 5.836, 7.498) eV); exp(-iwt) sign (Im eps > 0).
    Agrees with Weaver et al., PRB 12, 1293 (1975) within ~0.1 in n, k (633 nm: n = 3.68, k = 2.89
    vs Weaver 3.62, 2.91; Palik ~3.6, 2.9).  Note: in 250-850 nm W is interband dominated,
    Re eps = +2..+6, Im eps = 12..21 (not a Drude metal here).
HfO2   (amorphous / fine-polycrystalline e-beam film, 112.7 nm on c-Si)
    D. Franta, D. Necas, I. Ohlidal, "Universal dispersion model for characterization of optical
    thin films over wide spectral range: application to hafnia", Appl. Opt. 54, 9108 (2015),
    doi:10.1364/AO.54.009108 (Kramers-Kronig consistent, includes the Urbach tail; subsampled to
    5 nm).  633 nm: n = 2.088, k = 0; 250 nm: n = 2.38, k = 0.006.  (ALD/sputtered films are
    typically 0.05-0.15 lower in n; a 1-2 nm gate dielectric is optically minor.)
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

MATERIALS = ("air", "Si", "SiO2", "Si3N4")
HC_EV_NM = 1239.84193  # h*c in eV*nm

# --- Si table: (lambda_um, n, k) ------------------------------------------------------------
# Aspnes & Studna 1983 (only points below Green's first wavelength)
_SI_ASPNES_UV = np.array([
    [0.2066, 1.010, 2.909],
    [0.2101, 1.083, 2.982],
    [0.2138, 1.133, 3.045],
    [0.2175, 1.186, 3.120],
    [0.2214, 1.247, 3.206],
    [0.2254, 1.340, 3.302],
    [0.2296, 1.471, 3.366],
    [0.2339, 1.579, 3.353],
    [0.2384, 1.589, 3.354],
    [0.2431, 1.571, 3.429],
])
# Green 2008, 250-910 nm (10 nm step)
_SI_GREEN = np.array([
    [0.250, 1.6650, 3.6650], [0.260, 1.7570, 4.0840], [0.270, 2.0680, 4.6800],
    [0.280, 2.9590, 5.2870], [0.290, 4.3560, 5.2860], [0.300, 4.9760, 4.2340],
    [0.310, 5.1210, 3.5980], [0.320, 5.1120, 3.3030], [0.330, 5.1950, 3.1000],
    [0.340, 5.3010, 2.9770], [0.350, 5.4940, 2.9380], [0.360, 6.0260, 2.9660],
    [0.370, 6.8910, 2.1710], [0.380, 6.6160, 9.4600e-01], [0.390, 6.0390, 4.4500e-01],
    [0.400, 5.6130, 2.9600e-01], [0.410, 5.3300, 2.2700e-01], [0.420, 5.1190, 1.7600e-01],
    [0.430, 4.9490, 1.3800e-01], [0.440, 4.8120, 1.0700e-01], [0.450, 4.6910, 8.6302e-02],
    [0.460, 4.5870, 7.1381e-02], [0.470, 4.4970, 6.2086e-02], [0.480, 4.4190, 5.5004e-02],
    [0.490, 4.3500, 4.9131e-02], [0.500, 4.2940, 4.4165e-02], [0.510, 4.2410, 3.9367e-02],
    [0.520, 4.1930, 3.6415e-02], [0.530, 4.1510, 3.3108e-02], [0.540, 4.1120, 3.0295e-02],
    [0.550, 4.0770, 2.7968e-02], [0.560, 4.0450, 2.5758e-02], [0.570, 4.0150, 2.4131e-02],
    [0.580, 3.9880, 2.2524e-02], [0.590, 3.9630, 2.1081e-02], [0.600, 3.9400, 1.9934e-02],
    [0.610, 3.9180, 1.8446e-02], [0.620, 3.8980, 1.7367e-02], [0.630, 3.8790, 1.6444e-02],
    [0.640, 3.8610, 1.5432e-02], [0.650, 3.8440, 1.4431e-02], [0.660, 3.8280, 1.3498e-02],
    [0.670, 3.8130, 1.2743e-02], [0.680, 3.7980, 1.1905e-02], [0.690, 3.7840, 1.1201e-02],
    [0.700, 3.7720, 1.0528e-02], [0.710, 3.7590, 1.0057e-02], [0.720, 3.7480, 9.6257e-03],
    [0.730, 3.7370, 8.9461e-03], [0.740, 3.7270, 8.3620e-03], [0.750, 3.7170, 7.8185e-03],
    [0.760, 3.7080, 7.1970e-03], [0.770, 3.6990, 6.7402e-03], [0.780, 3.6910, 6.3933e-03],
    [0.790, 3.6830, 5.8340e-03], [0.800, 3.6750, 5.4113e-03], [0.810, 3.6680, 4.9955e-03],
    [0.820, 3.6610, 4.6134e-03], [0.830, 3.6540, 4.2734e-03], [0.840, 3.6470, 3.9439e-03],
    [0.850, 3.6410, 3.6120e-03], [0.860, 3.6350, 3.2781e-03], [0.870, 3.6300, 2.9839e-03],
    [0.880, 3.6240, 2.6821e-03], [0.890, 3.6190, 2.4293e-03], [0.900, 3.6140, 2.1701e-03],
    [0.910, 3.6090, 1.9625e-03],
])
_SI_TABLE = np.concatenate([_SI_ASPNES_UV, _SI_GREEN], axis=0)
_SI_WL_RANGE_NM = (_SI_TABLE[0, 0] * 1e3, _SI_TABLE[-1, 0] * 1e3)

# interpolators in photon energy (ascending energy)
_E_si = HC_EV_NM / (_SI_TABLE[::-1, 0] * 1e3)
_si_n = PchipInterpolator(_E_si, _SI_TABLE[::-1, 1], extrapolate=False)
_si_k = PchipInterpolator(_E_si, _SI_TABLE[::-1, 2], extrapolate=False)


def _as_wl(wl_nm):
    return np.atleast_1d(np.asarray(wl_nm, dtype=np.float64))


def nk_si(wl_nm):
    """Complex refractive index N = n + ik of crystalline Si (Green 2008 / Aspnes-Studna 1983)."""
    wl = _as_wl(wl_nm)
    if np.any(wl < _SI_WL_RANGE_NM[0] - 1e-9) or np.any(wl > _SI_WL_RANGE_NM[1] + 1e-9):
        raise ValueError(f"Si table covers {_SI_WL_RANGE_NM[0]:.1f}-{_SI_WL_RANGE_NM[1]:.1f} nm")
    E = HC_EV_NM / wl
    return _si_n(E) + 1j * _si_k(E)


def nk_sio2(wl_nm):
    """Malitson 1965 fused-silica Sellmeier (k = 0)."""
    l2 = (_as_wl(wl_nm) * 1e-3) ** 2
    n2 = (1.0 + 0.6961663 * l2 / (l2 - 0.0684043 ** 2)
          + 0.4079426 * l2 / (l2 - 0.1162414 ** 2)
          + 0.8974794 * l2 / (l2 - 9.896161 ** 2))
    return np.sqrt(n2) + 0j


def nk_si3n4(wl_nm):
    """Philipp 1973 Si3N4 (Baak 1982 single-term Sellmeier), k = 0."""
    l2 = (_as_wl(wl_nm) * 1e-3) ** 2
    n2 = 1.0 + 2.8939 * l2 / (l2 - 0.13967 ** 2)
    return np.sqrt(n2) + 0j


def nk(name, wl_nm):
    """Complex refractive index N = n + ik (k >= 0) of a named material.
    Names: MATERIALS ("air", "Si", "SiO2", "Si3N4") + EXTRA_MATERIALS ("SiGe", "polySi", "aSi",
    "TiN", "W", "HfO2"); aliases "poly-Si", "a-Si"; "SiGeNN" = Si(1-x)Ge(x) with x = NN/100."""
    if name == "air":
        return np.ones_like(_as_wl(wl_nm)) + 0j
    if name == "Si":
        return nk_si(wl_nm)
    if name == "SiO2":
        return nk_sio2(wl_nm)
    if name == "Si3N4":
        return nk_si3n4(wl_nm)
    return _nk_extra(name, wl_nm)


def eps(name, wl_nm):
    """Complex permittivity eps = N^2 (Im >= 0, exp(-i w t) convention). Shape (W,)."""
    return nk(name, wl_nm) ** 2


def eps_table(wl_nm, names=MATERIALS):
    """(W, n_mat) complex permittivity table, columns in the order of `names`."""
    return np.stack([eps(nm, wl_nm) for nm in names], axis=1)


def nk_table(wl_nm, names=MATERIALS):
    """(W, n_mat) complex refractive-index table."""
    return np.stack([nk(nm, wl_nm) for nm in names], axis=1)


# =============================================================================================
# GAA extension (SPEC v2.0): SiGe, poly-Si, a-Si, TiN, W, HfO2  (sources in the module docstring)
# =============================================================================================
EXTRA_MATERIALS = ("SiGe", "polySi", "aSi", "TiN", "W", "HfO2")
ALL_MATERIALS = MATERIALS + EXTRA_MATERIALS
_ALIASES = {"poly-Si": "polySi", "polysilicon": "polySi", "a-Si": "aSi", "SiGe30": "SiGe",
            "Si0.7Ge0.3": "SiGe"}
SIGE_DEFAULT_XGE = 0.30
POLYSI_FRACTIONS = (0.85, 0.10, 0.05)   # Bruggeman: c-Si, a-Si, void

# (lambda_um, n, k) tables from refractiveindex.info (public domain), see docstring
_TIN_SHKONDIN = np.array([
    [0.22652, 1.8542, 1.6618], [0.23284, 1.9100, 1.6632], [0.23917, 1.9629, 1.6605], [0.24549, 2.0122, 1.6543],
    [0.25181, 2.0575, 1.6455], [0.25814, 2.0989, 1.6350], [0.26446, 2.1366, 1.6237], [0.27079, 2.1709, 1.6122],
    [0.27712, 2.2026, 1.6010], [0.28345, 2.2322, 1.5904], [0.28978, 2.2606, 1.5804], [0.29611, 2.2882, 1.5706],
    [0.30244, 2.3155, 1.5606], [0.30877, 2.3427, 1.5499], [0.31511, 2.3696, 1.5378], [0.32144, 2.3958, 1.5239],
    [0.32778, 2.4208, 1.5078], [0.33412, 2.4440, 1.4897], [0.34045, 2.4645, 1.4697], [0.34679, 2.4821, 1.4484],
    [0.35313, 2.4964, 1.4265], [0.35947, 2.5074, 1.4047], [0.36581, 2.5155, 1.3837], [0.37215, 2.5212, 1.3639],
    [0.37849, 2.5251, 1.3453], [0.38483, 2.5273, 1.3280], [0.39117, 2.5277, 1.3121], [0.39752, 2.5267, 1.2991],
    [0.40386, 2.5280, 1.2891], [0.4102, 2.5298, 1.2777], [0.41654, 2.5390, 1.2628], [0.42289, 2.5437, 1.2587],
    [0.42923, 2.5404, 1.2378], [0.43558, 2.5519, 1.2206], [0.44192, 2.5497, 1.1969], [0.44827, 2.5485, 1.1793],
    [0.45461, 2.5505, 1.1568], [0.46096, 2.5486, 1.1275], [0.4673, 2.5392, 1.0949], [0.47365, 2.5220, 1.0627],
    [0.47999, 2.4982, 1.0330], [0.48634, 2.4693, 1.0071], [0.49268, 2.4367, 0.9853], [0.49903, 2.4014, 0.9677],
    [0.50537, 2.3642, 0.9542], [0.51172, 2.3256, 0.9444], [0.51806, 2.2862, 0.9382], [0.5244, 2.2462, 0.9354],
    [0.53075, 2.2058, 0.9357], [0.53709, 2.1652, 0.9390], [0.54344, 2.1246, 0.9451], [0.54978, 2.0841, 0.9539],
    [0.55612, 2.0438, 0.9654], [0.56246, 2.0039, 0.9793], [0.56881, 1.9643, 0.9958], [0.57515, 1.9253, 1.0146],
    [0.58149, 1.8869, 1.0357], [0.58783, 1.8493, 1.0592], [0.59417, 1.8126, 1.0848], [0.60051, 1.7769, 1.1125],
    [0.60685, 1.7423, 1.1423], [0.61318, 1.7089, 1.1740], [0.61952, 1.6769, 1.2076], [0.62586, 1.6464, 1.2428],
    [0.63219, 1.6174, 1.2797], [0.63853, 1.5901, 1.3179], [0.64486, 1.5644, 1.3574], [0.65119, 1.5405, 1.3981],
    [0.65752, 1.5184, 1.4396], [0.66386, 1.4981, 1.4820], [0.67019, 1.4795, 1.5250], [0.67652, 1.4627, 1.5686],
    [0.68284, 1.4475, 1.6124], [0.68917, 1.4341, 1.6566], [0.6955, 1.4222, 1.7009], [0.70182, 1.4119, 1.7452],
    [0.70814, 1.4030, 1.7895], [0.71447, 1.3956, 1.8336], [0.72079, 1.3895, 1.8776], [0.72711, 1.3846, 1.9213],
    [0.73343, 1.3809, 1.9648], [0.73974, 1.3783, 2.0079], [0.74606, 1.3768, 2.0506], [0.75237, 1.3763, 2.0930],
    [0.75869, 1.3767, 2.1350], [0.765, 1.3780, 2.1766], [0.77131, 1.3801, 2.2178], [0.77762, 1.3829, 2.2585],
    [0.78392, 1.3865, 2.2988], [0.79023, 1.3908, 2.3387], [0.79653, 1.3957, 2.3781], [0.80283, 1.4013, 2.4171],
    [0.80913, 1.4074, 2.4557], [0.81543, 1.4140, 2.4938], [0.82173, 1.4211, 2.5315], [0.82803, 1.4288, 2.5688],
    [0.83432, 1.4368, 2.6056], [0.84061, 1.4453, 2.6421], [0.8469, 1.4542, 2.6782], [0.85319, 1.4635, 2.7138],
    [0.85947, 1.4732, 2.7491], [0.86576, 1.4832, 2.7839], [0.87204, 1.4935, 2.8184], [0.87832, 1.5041, 2.8526],
    [0.8846, 1.5150, 2.8863], [0.89087, 1.5262, 2.9197], [0.89714, 1.5376, 2.9528], [0.89871, 1.5405, 2.9610],
])
_HFO2_FRANTA = np.array([
    [0.22508, 2.5566, 0.0195], [0.23032, 2.5046, 0.009419], [0.23569, 2.4609, 0.007087], [0.24118, 2.4257, 0.006337],
    [0.2468, 2.3955, 0.005953], [0.25182, 2.3722, 0.006138], [0.25694, 2.3514, 0.006926], [0.26217, 2.3333, 0.008105],
    [0.26751, 2.3178, 0.009092], [0.27295, 2.3043, 0.009263], [0.27851, 2.2920, 0.008397], [0.28418, 2.2802, 0.006817],
    [0.28996, 2.2685, 0.005092], [0.29501, 2.2586, 0.00384], [0.30015, 2.2491, 0.002918], [0.30538, 2.2400, 0.002302],
    [0.3107, 2.2314, 0.001909], [0.31611, 2.2234, 0.001656], [0.32162, 2.2159, 0.001479], [0.32722, 2.2089, 0.001343],
    [0.33292, 2.2022, 0.001227], [0.33872, 2.1959, 0.001125], [0.34462, 2.1899, 0.001031], [0.35062, 2.1843, 0.0009432],
    [0.3557, 2.1798, 0.0008748], [0.36086, 2.1754, 0.0008099], [0.36609, 2.1713, 0.0007483], [0.3714, 2.1673, 0.0006897],
    [0.37678, 2.1635, 0.0006338], [0.38224, 2.1598, 0.0005804], [0.38778, 2.1563, 0.0005292], [0.39341, 2.1529, 0.0004801],
    [0.39911, 2.1497, 0.0004329], [0.40489, 2.1465, 0.0003874], [0.41076, 2.1435, 0.0003434], [0.41672, 2.1405, 0.0003009],
    [0.42276, 2.1377, 0.0002596], [0.42888, 2.1350, 0.0002195], [0.4351, 2.1324, 0.0001803], [0.44014, 2.1303, 0.0001497],
    [0.44524, 2.1284, 0.0001196], [0.45039, 2.1264, 9.005e-05], [0.45561, 2.1246, 6.089e-05], [0.46088, 2.1227, 3.213e-05],
    [0.46622, 2.1209, 3.712e-06], [0.47162, 2.1192, 1.095e-20], [0.47708, 2.1175, 3.003e-21], [0.4826, 2.1159, 8.197e-22],
    [0.48819, 2.1143, 2.227e-22], [0.49384, 2.1127, 6.027e-23], [0.49956, 2.1112, 1.625e-23], [0.50535, 2.1098, 4.369e-24],
    [0.5112, 2.1084, 1.171e-24], [0.51712, 2.1070, 3.134e-25], [0.52311, 2.1056, 8.37e-26], [0.52916, 2.1043, 2.232e-26],
    [0.53529, 2.1030, 5.948e-27], [0.54149, 2.1018, 1.584e-27], [0.54776, 2.1006, 4.216e-28], [0.5541, 2.0994, 1.123e-28],
    [0.56052, 2.0982, 2.99e-29], [0.56701, 2.0971, 7.972e-30], [0.57357, 2.0960, 2.128e-30], [0.58022, 2.0949, 5.686e-31],
    [0.58525, 2.0942, 2.116e-31], [0.59032, 2.0934, 7.882e-32], [0.59544, 2.0926, 2.94e-32], [0.60061, 2.0919, 1.098e-32],
    [0.60581, 2.0912, 4.106e-33], [0.61107, 2.0905, 1.538e-33], [0.61637, 2.0898, 5.77e-34], [0.62171, 2.0891, 2.169e-34],
    [0.6271, 2.0884, 8.165e-35], [0.63254, 2.0877, 3.08e-35], [0.63803, 2.0871, 1.165e-35], [0.64356, 2.0864, 4.411e-36],
    [0.64914, 2.0858, 1.675e-36], [0.65477, 2.0852, 6.374e-37], [0.66045, 2.0846, 2.431e-37], [0.66618, 2.0840, 9.297e-38],
    [0.67195, 2.0834, 3.564e-38], [0.67778, 2.0828, 1.37e-38], [0.68366, 2.0823, 5.28e-39], [0.68959, 2.0817, 2.041e-39],
    [0.69557, 2.0812, 7.908e-40], [0.7016, 2.0806, 3.074e-40], [0.70769, 2.0801, 1.198e-40], [0.71382, 2.0796, 4.686e-41],
    [0.72001, 2.0791, 1.838e-41], [0.72626, 2.0786, 7.232e-42], [0.73255, 2.0781, 2.855e-42], [0.73891, 2.0776, 1.131e-42],
    [0.74531, 2.0771, 4.492e-43], [0.75178, 2.0766, 1.791e-43], [0.7583, 2.0762, 7.165e-44], [0.76487, 2.0757, 2.876e-44],
    [0.77151, 2.0753, 1.159e-44], [0.7782, 2.0748, 4.684e-45], [0.78495, 2.0744, 1.9e-45], [0.79175, 2.0740, 7.738e-46],
    [0.79862, 2.0735, 3.163e-46], [0.80554, 2.0731, 1.297e-46], [0.81253, 2.0727, 5.342e-47], [0.81958, 2.0723, 2.208e-47],
    [0.82669, 2.0719, 9.161e-48], [0.83385, 2.0715, 3.816e-48], [0.84108, 2.0711, 1.595e-48], [0.84838, 2.0708, 6.697e-49],
    [0.85574, 2.0704, 2.822e-49], [0.86316, 2.0700, 1.194e-49], [0.87064, 2.0697, 5.072e-50], [0.87567, 2.0694, 2.872e-50],
    [0.88072, 2.0692, 1.63e-50], [0.88581, 2.0689, 9.262e-51], [0.89092, 2.0687, 5.274e-51], [0.89607, 2.0685, 3.008e-51],
    [0.89865, 2.0684, 2.274e-51],
])
_ASI_PIERCE = np.array([
    [0.1907, 0.9510, 2.0700], [0.2066, 1.1100, 2.2800], [0.2254, 1.3500, 2.5100], [0.248, 1.6900, 2.7600],
    [0.2583, 1.8600, 2.8500], [0.2695, 2.0700, 2.9300], [0.2818, 2.3000, 2.9900], [0.2952, 2.5600, 3.0400],
    [0.31, 2.8700, 3.0600], [0.3263, 3.2100, 3.0000], [0.3444, 3.5500, 2.8800], [0.3543, 3.7300, 2.7900],
    [0.3647, 3.9000, 2.6600], [0.3875, 4.1700, 2.3800], [0.4133, 4.3800, 2.0200], [0.4428, 4.4700, 1.6400],
    [0.4769, 4.4900, 1.2800], [0.496, 4.4700, 1.1200], [0.5166, 4.4600, 0.9690], [0.5636, 4.3600, 0.6900],
    [0.6199, 4.2300, 0.4610], [0.6526, 4.1700, 0.3630], [0.6888, 4.0900, 0.2710], [0.7293, 4.0100, 0.1990],
    [0.7749, 3.9300, 0.1360], [0.8266, 3.8600, 0.0812], [0.8856, 3.7700, 0.0401], [0.9538, 3.6800, 0],
    [1.033, 3.6100, 0],
])
_SIGE_JELLISON_X065 = np.array([
    [0.24, 1.5720, 3.2710], [0.242, 1.5760, 3.3040], [0.244, 1.6010, 3.3510], [0.246, 1.6160, 3.3930],
    [0.248, 1.6350, 3.4630], [0.25, 1.6550, 3.5100], [0.252, 1.6750, 3.5720], [0.254, 1.7100, 3.6380],
    [0.256, 1.7370, 3.7050], [0.258, 1.7690, 3.7770], [0.26, 1.8030, 3.8480], [0.262, 1.8560, 3.9340],
    [0.264, 1.9150, 4.0110], [0.266, 1.9680, 4.1060], [0.268, 2.0300, 4.1880], [0.27, 2.1280, 4.2900],
    [0.272, 2.2140, 4.3850], [0.274, 2.3230, 4.4860], [0.276, 2.4410, 4.5850], [0.278, 2.5980, 4.6710],
    [0.28, 2.7780, 4.7620], [0.282, 2.9880, 4.8320], [0.284, 3.2030, 4.8700], [0.286, 3.4660, 4.8620],
    [0.288, 3.6970, 4.7920], [0.29, 3.9160, 4.6840], [0.292, 4.0930, 4.5420], [0.294, 4.2320, 4.3810],
    [0.296, 4.3340, 4.2280], [0.298, 4.3980, 4.0860], [0.3, 4.4430, 3.9540], [0.304, 4.5030, 3.7270],
    [0.308, 4.5230, 3.5520], [0.312, 4.5340, 3.4140], [0.316, 4.5520, 3.2980], [0.32, 4.5700, 3.2000],
    [0.324, 4.5860, 3.1240], [0.328, 4.6060, 3.0490], [0.332, 4.6300, 2.9810], [0.336, 4.6490, 2.9290],
    [0.34, 4.6670, 2.8830], [0.344, 4.7030, 2.8310], [0.348, 4.7270, 2.7970], [0.352, 4.7610, 2.7640],
    [0.356, 4.8090, 2.7270], [0.36, 4.8550, 2.7010], [0.364, 4.9090, 2.6710], [0.368, 4.9740, 2.6350],
    [0.372, 5.0450, 2.5930], [0.376, 5.1160, 2.5440], [0.38, 5.1900, 2.4870], [0.384, 5.2690, 2.4150],
    [0.388, 5.3380, 2.3470], [0.392, 5.4010, 2.2770], [0.396, 5.4690, 2.1960], [0.4, 5.5430, 2.1080],
    [0.404, 5.6190, 2.0020], [0.408, 5.6890, 1.8850], [0.412, 5.7490, 1.7510], [0.416, 5.7940, 1.6050],
    [0.42, 5.8160, 1.4580], [0.43, 5.7770, 1.0670], [0.44, 5.6330, 0.7700], [0.45, 5.4420, 0.5650],
    [0.46, 5.2660, 0.4330], [0.47, 5.1170, 0.3460], [0.48, 4.9870, 0.2850], [0.49, 4.8810, 0.2350],
    [0.5, 4.7900, 0.1960], [0.51, 4.7030, 0.1650], [0.52, 4.6260, 0.1460], [0.53, 4.5650, 0.1260],
    [0.54, 4.5020, 0.1140], [0.55, 4.4490, 0.1010], [0.56, 4.4000, 0.0900], [0.57, 4.3590, 0.0800],
    [0.58, 4.3150, 0.0710], [0.59, 4.2770, 0.0650], [0.6, 4.2460, 0.0590], [0.61, 4.2140, 0.0530],
    [0.62, 4.1810, 0.0460], [0.63, 4.1520, 0.0450], [0.64, 4.1280, 0.0450], [0.65, 4.1060, 0.0430],
    [0.66, 4.0870, 0.0430], [0.67, 4.0690, 0.0400], [0.68, 4.0520, 0.0360], [0.69, 4.0370, 0.0320],
    [0.7, 4.0160, 0.0280], [0.71, 4.0020, 0.0260], [0.72, 3.9850, 0.0220], [0.73, 3.9680, 0.0220],
    [0.74, 3.9530, 0.0210], [0.75, 3.9440, 0.0200], [0.76, 3.9340, 0.0190], [0.77, 3.9220, 0.0160],
    [0.78, 3.9090, 0.0150], [0.79, 3.9000, 0.0160], [0.8, 3.8900, 0.0140], [0.81, 3.8870, 0.0150],
    [0.82, 3.8690, 0.0170], [0.83, 3.8650, 0.0160], [0.84, 3.8440, 0.0130],
])
_SIGE_JELLISON_X085 = np.array([
    [0.24, 1.6490, 3.4040], [0.242, 1.6590, 3.4460], [0.244, 1.6640, 3.4910], [0.246, 1.6720, 3.5420],
    [0.248, 1.6830, 3.5960], [0.25, 1.7120, 3.6570], [0.252, 1.7400, 3.7240], [0.254, 1.7560, 3.8180],
    [0.256, 1.7870, 3.8790], [0.258, 1.8230, 3.9640], [0.26, 1.8640, 4.0600], [0.262, 1.9180, 4.1640],
    [0.264, 1.9660, 4.2550], [0.266, 2.0370, 4.3670], [0.268, 2.1190, 4.4870], [0.27, 2.2130, 4.6020],
    [0.272, 2.3340, 4.7310], [0.274, 2.4960, 4.8560], [0.276, 2.6540, 4.9690], [0.278, 2.8430, 5.0630],
    [0.28, 3.0660, 5.1490], [0.282, 3.3020, 5.2120], [0.284, 3.5610, 5.2360], [0.286, 3.8400, 5.2210],
    [0.288, 4.1610, 5.1450], [0.29, 4.4220, 4.9890], [0.292, 4.6220, 4.7940], [0.294, 4.7580, 4.5870],
    [0.296, 4.8710, 4.3830], [0.298, 4.9170, 4.1980], [0.3, 4.9500, 4.0380], [0.304, 4.9800, 3.7770],
    [0.308, 4.9770, 3.5820], [0.312, 4.9760, 3.4320], [0.316, 4.9880, 3.3140], [0.32, 5.0020, 3.2120],
    [0.324, 5.0280, 3.1220], [0.328, 5.0530, 3.0430], [0.332, 5.0850, 2.9770], [0.336, 5.1260, 2.9140],
    [0.34, 5.1610, 2.8640], [0.344, 5.2070, 2.8110], [0.348, 5.2600, 2.7770], [0.352, 5.3310, 2.7380],
    [0.356, 5.4220, 2.7000], [0.36, 5.5380, 2.6550], [0.364, 5.6700, 2.5980], [0.368, 5.8280, 2.5030],
    [0.372, 5.9970, 2.3490], [0.376, 6.1460, 2.1400], [0.38, 6.2340, 1.8740], [0.384, 6.2550, 1.5970],
    [0.388, 6.2260, 1.3550], [0.392, 6.1570, 1.1350], [0.396, 6.0630, 0.9410], [0.4, 5.9540, 0.7830],
    [0.404, 5.8420, 0.6510], [0.408, 5.7250, 0.5470], [0.412, 5.6110, 0.4670], [0.416, 5.5120, 0.4030],
    [0.42, 5.4180, 0.3510], [0.43, 5.1860, 0.2550], [0.44, 5.0290, 0.2060], [0.45, 4.8930, 0.1650],
    [0.46, 4.7720, 0.1420], [0.47, 4.6810, 0.1220], [0.48, 4.5950, 0.0980], [0.49, 4.5160, 0.0830],
    [0.5, 4.4520, 0.0700], [0.51, 4.3900, 0.0530], [0.52, 4.3320, 0.0440], [0.53, 4.2790, 0.0380],
    [0.54, 4.2390, 0.0390], [0.55, 4.2090, 0.0340], [0.56, 4.1700, 0.0270], [0.57, 4.1360, 0.0270],
    [0.58, 4.1010, 0.0230], [0.59, 4.0760, 0.0210], [0.6, 4.0450, 0.0180], [0.61, 4.0210, 0.0200],
    [0.62, 4.0040, 0.0130], [0.63, 3.9770, 0.0160], [0.64, 3.9690, 0.0100], [0.65, 3.9410, 0.004],
    [0.66, 3.9210, 0.004], [0.67, 3.9040, 0.003], [0.68, 3.8910, 0.007], [0.69, 3.8760, 0],
    [0.7, 3.8570, 0.003], [0.71, 3.8460, 0.009], [0.72, 3.8320, 0.0130], [0.73, 3.8310, 0.009],
    [0.74, 3.8160, 0.009], [0.75, 3.8030, 0.0100], [0.76, 3.7930, 0.0110], [0.77, 3.7840, 0.009],
    [0.78, 3.7790, 0.0100], [0.79, 3.7720, 0.008], [0.8, 3.7640, 0.0100], [0.81, 3.7590, 0.008],
    [0.82, 3.7530, 0.009], [0.83, 3.7520, 0.007], [0.84, 3.7500, 0.004],
])


def _pchip_nk(table):
    """PCHIP interpolators of n and k in photon energy for a (lambda_um, n, k) table."""
    t = table[np.argsort(table[:, 0])]
    E = HC_EV_NM / (t[::-1, 0] * 1e3)
    return (PchipInterpolator(E, t[::-1, 1], extrapolate=False),
            PchipInterpolator(E, t[::-1, 2], extrapolate=False),
            (t[0, 0] * 1e3, t[-1, 0] * 1e3))


def _make_table_nk(table, label, extrap_lo_e=None):
    """N(wl) from a table; optional linear-in-E extrapolation below the lowest table energy
    down to extrap_lo_e [eV] (LSQ line over the 6 lowest-energy points, k clipped >= 0)."""
    fn, fk, (wmin, wmax) = _pchip_nk(table)
    t = table[np.argsort(table[:, 0])][::-1]           # descending wavelength = ascending E
    E6 = HC_EV_NM / (t[:6, 0] * 1e3)
    cn = np.polyfit(E6, t[:6, 1], 1)
    ck = np.polyfit(E6, t[:6, 2], 1)
    e_min = HC_EV_NM / wmax

    def f(wl_nm):
        wl = _as_wl(wl_nm)
        E = HC_EV_NM / wl
        lo_ok = E >= e_min - 1e-12
        if extrap_lo_e is not None:
            lo_ok = lo_ok | (E >= extrap_lo_e)
        if np.any(wl < wmin - 1e-9) or not np.all(lo_ok):
            hi = wmax if extrap_lo_e is None else HC_EV_NM / extrap_lo_e
            raise ValueError(f"{label} data cover {wmin:.1f}-{hi:.1f} nm")
        n = fn(np.minimum(np.maximum(E, e_min), HC_EV_NM / wmin))
        k = fk(np.minimum(np.maximum(E, e_min), HC_EV_NM / wmin))
        below = E < e_min
        if np.any(below):
            n = np.where(below, np.polyval(cn, E), n)
            k = np.where(below, np.maximum(np.polyval(ck, E), 0.0), k)
        return n + 1j * np.maximum(k, 0.0)
    return f


_EXTRAP_850 = HC_EV_NM / 870.0      # allow extrapolation of the 840 nm-ending SiGe tables to 870 nm
nk_asi = _make_table_nk(_ASI_PIERCE, "a-Si (Pierce-Spicer)")
nk_tin = _make_table_nk(_TIN_SHKONDIN, "TiN (Shkondin ALD)")
nk_hfo2 = _make_table_nk(_HFO2_FRANTA, "HfO2 (Franta)")
_nk_sige065 = _make_table_nk(_SIGE_JELLISON_X065, "SiGe x_Si=0.65 (Jellison)", _EXTRAP_850)
_nk_sige085 = _make_table_nk(_SIGE_JELLISON_X085, "SiGe x_Si=0.85 (Jellison)", _EXTRAP_850)


def _sige_markers(fnk):
    """(E1, E2) critical-point markers [eV]: E1 = eps1 maximum in 2.5-3.6 eV, E2 = eps2 maximum
    in 3.9-4.6 eV, located on a fine PCHIP grid."""
    E = np.linspace(2.5, 4.6, 4201)
    e = fnk(HC_EV_NM / E) ** 2
    m1 = E <= 3.6
    m2 = E >= 3.9
    return float(E[m1][np.argmax(e.real[m1])]), float(E[m2][np.argmax(e.imag[m2])])


_SIGE_ENDS = ((0.35, _nk_sige065), (0.15, _nk_sige085))     # (x_Ge, N(wl)) Ge-rich first
_SIGE_MARK = tuple(_sige_markers(f) for _, f in _SIGE_ENDS)
_SIGE_E_LO, _SIGE_E_HI = HC_EV_NM / 870.0, HC_EV_NM / 240.0   # fixed anchors = model range


def nk_sige(wl_nm, x_ge=SIGE_DEFAULT_XGE):
    """Si(1-x)Ge(x), 0.15 <= x <= 0.35, from Jellison 1993 x_Si = 0.65 / 0.85 tables by
    critical-point (E1, E2) aligned interpolation (see module docstring)."""
    x_ge = float(x_ge)
    if not 0.15 - 1e-9 <= x_ge <= 0.35 + 1e-9:
        raise ValueError("SiGe model covers Ge fraction 0.15-0.35")
    wl = _as_wl(wl_nm)
    E = HC_EV_NM / wl
    (xa, fa), (xb, fb) = _SIGE_ENDS
    w = (xa - x_ge) / (xa - xb)                       # weight of the Ge-poor end (x_Ge = 0.15)
    anc_a = np.array([_SIGE_E_LO, *_SIGE_MARK[0], _SIGE_E_HI])
    anc_b = np.array([_SIGE_E_LO, *_SIGE_MARK[1], _SIGE_E_HI])
    anc_t = (1 - w) * anc_a + w * anc_b
    if np.any(E > _SIGE_E_HI * (1 + 1e-12)) or np.any(E < _SIGE_E_LO * (1 - 1e-12)):
        raise ValueError("SiGe model covers 240-870 nm")
    Ea = np.interp(E, anc_t, anc_a)
    Eb = np.interp(E, anc_t, anc_b)
    eps_t = (1 - w) * fa(HC_EV_NM / Ea) ** 2 + w * fb(HC_EV_NM / Eb) ** 2
    return _sqrt_phys(eps_t)


def _sqrt_phys(e):
    """N = sqrt(eps) on the branch Im N >= 0 (Re N >= 0 if Im N = 0)."""
    n = np.sqrt(np.asarray(e, np.complex128))
    flip = (n.imag < 0) | ((n.imag == 0) & (n.real < 0))
    return np.where(flip, -n, n)


def bruggeman(eps_list, fracs):
    """Bruggeman effective permittivity (W,) of components eps_list [(W,) ...] with volume
    fractions fracs (sum 1):  sum_i f_i (eps_i - e)/(eps_i + 2 e) = 0.  Solved as a polynomial in e
    per wavelength; the physical root (Im e >= 0) closest to the linear average is returned."""
    eps_list = [np.atleast_1d(np.asarray(e, np.complex128)) for e in eps_list]
    f = np.asarray(fracs, np.float64)
    if abs(f.sum() - 1) > 1e-9 or np.any(f < 0):
        raise ValueError("fractions must be >= 0 and sum to 1")
    W = max(e.size for e in eps_list)
    E = np.stack([np.broadcast_to(e, (W,)) for e in eps_list], axis=1)    # (W, n)
    lin = E @ f
    out = np.empty(W, np.complex128)
    for w in range(W):
        poly = np.zeros(1, np.complex128)
        for i in range(len(f)):
            if f[i] == 0:
                continue
            term = np.array([-1.0, E[w, i]], np.complex128) * f[i]           # f_i (eps_i - e)
            for j in range(len(f)):
                if j != i and f[j] > 0:
                    term = np.polymul(term, np.array([2.0, E[w, j]]))        # (eps_j + 2 e)
            poly = np.polyadd(poly, term)
        r = np.roots(poly)
        r = r[r.imag >= -1e-9 * np.abs(r)]
        out[w] = r[np.argmin(np.abs(r - lin[w]))]
    return out


def nk_polysi(wl_nm, fractions=POLYSI_FRACTIONS):
    """Poly-Si: Bruggeman EMA of c-Si (Green 2008), a-Si (Pierce-Spicer 1972) and void."""
    wl = _as_wl(wl_nm)
    e = bruggeman([nk_si(wl) ** 2, nk_asi(wl) ** 2, np.ones(wl.size)], fractions)
    return _sqrt_phys(e)


def nk_w(wl_nm):
    """Tungsten, Rakic et al. 1998 Lorentz-Drude model (exp(-iwt): Im eps > 0)."""
    w = HC_EV_NM / _as_wl(wl_nm)                       # photon energy [eV]
    wp, f0, g0 = 13.22, 0.206, 0.064
    e = 1 - f0 * wp ** 2 / (w * (w + 1j * g0))
    for fj, gj, wj in ((0.054, 0.530, 1.004), (0.166, 1.281, 1.917),
                       (0.706, 3.332, 3.580), (2.590, 5.836, 7.498)):
        e = e + fj * wp ** 2 / ((wj ** 2 - w ** 2) - 1j * w * gj)
    return _sqrt_phys(e)


def _nk_extra(name, wl_nm):
    import re
    key = _ALIASES.get(name, name)
    if key == "SiGe":
        return nk_sige(wl_nm)
    m = re.fullmatch(r"SiGe(\d{2})", key)
    if m:
        return nk_sige(wl_nm, int(m.group(1)) / 100.0)
    fn = {"polySi": nk_polysi, "aSi": nk_asi, "TiN": nk_tin, "W": nk_w, "HfO2": nk_hfo2}.get(key)
    if fn is None:
        raise KeyError(f"unknown material {name!r}; known: {ALL_MATERIALS} (+ 'SiGeNN')")
    return fn(wl_nm)
