"""Core mathematical library for Paper VIII:
Relativistic & UV Completion of the Co-Arising Gravitational Vacuum
(Vasubandhu 4-Strata Master Action: Akasa - Vayu - Ap - Prthivi).
"""

from __future__ import annotations

import math
import numpy as np

# Fundamental SI constants
G_SI = 6.67430e-11
C_SI = 2.99792458e8
HBAR_SI = 1.054571817e-34
EV_J = 1.602176634e-19
M_SUN = 1.98847e30
AU_M = 1.495978707e11
PC_M = 3.085677581491367e16
KPC_M = 1.0e3 * PC_M
MPC_M = 1.0e6 * PC_M

# Canonical astrophysical/cosmological constants
H0_SI = 67.4e3 / MPC_M
RHO_CRIT_0 = 3.0 * H0_SI**2 / (8.0 * math.pi * G_SI)
OMEGA_M = 0.315
OMEGA_DM = 0.264
OMEGA_L = 0.685
A0_SI = 1.20e-10
K2_CANON = 0.5 * (A0_SI / (C_SI * H0_SI)) ** 2
U_EXT_MW = ((232.0e3) ** 2) / (8.18 * KPC_M) / A0_SI  # 1.7768

# Derived Water vacuum polarization energy density u_Water = a_0^2 / (8 pi G)
U_WATER_J_M3 = A0_SI**2 / (8.0 * math.pi * G_SI)
LAMBDA_W_EV = ((U_WATER_J_M3 * (HBAR_SI * C_SI) ** 3) ** 0.25) / EV_J  # 0.8010 meV


# ---------------------------------------------------------------------------
# 1. Zero-Parameter Convex Extra-Field AQUAL Kinetic Law (Law 3: Simple-Extra)
# ---------------------------------------------------------------------------

def aqual_chi(x: np.ndarray | float, x_max: float = 0.999999) -> np.ndarray | float:
    """Convex extra-field AQUAL response chi(x) = x / (1 - x) for 0 <= x < 1.
    Derived from J(X) = -ln(1 - sqrt(X)) - sqrt(X) - X/2, X = |D phi|^2 / a_eff^2.
    """
    xc = np.minimum(np.asarray(x, dtype=float), x_max)
    res = xc / (1.0 - xc)
    return float(res) if np.ndim(x) == 0 else res


def aqual_dchi_dx(x: np.ndarray | float, x_max: float = 0.999999) -> np.ndarray | float:
    """Exact derivative d chi / dx = 1 / (1 - x)^2 > 0 everywhere."""
    xc = np.minimum(np.asarray(x, dtype=float), x_max)
    res = 1.0 / ((1.0 - xc) ** 2)
    return float(res) if np.ndim(x) == 0 else res


def aqual_x_of_y(y: np.ndarray | float) -> np.ndarray | float:
    """Exact inverse of y = x^2 / (1 - x): x(y) = (-y + sqrt(y^2 + 4 y)) / 2."""
    ya = np.maximum(np.asarray(y, dtype=float), 0.0)
    res = 0.5 * (-ya + np.sqrt(ya * ya + 4.0 * ya))
    return float(res) if np.ndim(y) == 0 else res


def a_eff_attenuating(x_depth: np.ndarray | float, x0: float) -> np.ndarray | float:
    """Attenuating (s = -1) Co-Arising Water acceleration scale."""
    xd = np.asarray(x_depth, dtype=float)
    res = A0_SI / (1.0 + (xd / x0) ** 2)
    return float(res) if np.ndim(x_depth) == 0 else res


def c_max_from_coexistence(delta_max: float = 2000.0, energy_ratio: float = 1.0) -> tuple[float, float]:
    """Derive c_max (m/s) and x_0 = c_max^2 / c^2 from Water-Wind coexistence:
    rho_max * c_max^2 = energy_ratio * a_0^2 / (8 pi G)
    => x_0 = energy_ratio * (2 / 3) * K_2 / delta_max.
    """
    x0 = energy_ratio * (2.0 / 3.0) * K2_CANON / delta_max
    c_max = C_SI * math.sqrt(x0)
    return c_max, x0


def lambda_d_from_pngb(f_w_gev: float) -> float:
    """PNGB / dark-axion coherence length lambda_D (in pc) from
    V(theta) = Lambda_W^4 [1 - cos(theta / f_W)]:
    lambda_D = hbar c * f_W / Lambda_W^2.
    """
    f_w_ev = f_w_gev * 1.0e9
    lam_ev_inv = f_w_ev / (LAMBDA_W_EV**2)
    lam_m = lam_ev_inv * (HBAR_SI * C_SI / EV_J)
    return lam_m / PC_M


# ---------------------------------------------------------------------------
# 2. Exact Einstein-Aether PPN & Stability Formulas (Foster & Jacobson 2006)
# ---------------------------------------------------------------------------

def einstein_aether_diagnostics(c1: float, c2: float, c3: float, c4: float) -> dict:
    """Exact Foster & Jacobson (2006) + Jacobson (2008) Einstein-Aether
    wave speeds, ghost positivity, G_cosmo/G_N, and PPN (alpha_1, alpha_2).
    """
    c13 = c1 + c3
    c14 = c1 + c4
    c123 = c1 + c2 + c3
    c_minus = c1 - c3

    # Tensor (spin-2 GW) speed squared
    cT2 = 1.0 / (1.0 - c13)
    # Vector (spin-1) speed squared & positive energy check
    cV2 = (2.0 * c1 - c1**2 + c3**2) / (2.0 * c14 * (1.0 - c13)) if abs(c14) > 1e-30 else float("inf")
    # Scalar (spin-0) speed squared
    cS2 = (c123 * (2.0 - c14)) / (c14 * (1.0 - c13) * (2.0 + c13 + 3.0 * c2)) if abs(c14) > 1e-30 else float("inf")

    # No-ghost conditions (positive kinetic energy of spin-2, spin-1, spin-0):
    #   Spin-2: 1 - c13 > 0
    #   Spin-1: 2 c1 - c1^2 + c3^2 > 0 and c14 > 0  (Wait: exact is c14 > 0, 2c1 - c1^2 + c3^2 > 0)
    #   Spin-0: c14 * (2 - c14) > 0 and c123 / (2 + c13 + 3 c2) > 0
    no_ghost_T = (1.0 - c13) > 0.0
    no_ghost_V = (c14 > 0.0) and ((2.0 * c1 - c1**2 + c3**2) > 0.0)
    no_ghost_S = (c14 > 0.0) and ((2.0 - c14) > 0.0) and (c123 > 0.0) and ((2.0 + c13 + 3.0 * c2) > 0.0)

    # Exact Foster & Jacobson (2006, Phys. Rev. D 73, 064015, Eqs. 51-52):
    #   alpha_1 = -8 (c3^2 + c1 c4) / (2 c1 - c1^2 + c3^2)
    #   alpha_2 = (alpha_1 / 2) - [ (c1 + 2 c3 - c4)(2 c1 + 3 c2 + c3 + c4) ] / [ c123 (2 - c14) ]
    denom_a1 = 2.0 * c1 - c1**2 + c3**2
    alpha_1 = -8.0 * (c3**2 + c1 * c4) / denom_a1 if abs(denom_a1) > 1e-30 else float("nan")
    denom_a2 = c123 * (2.0 - c14)
    alpha_2 = (
        0.5 * alpha_1
        - ((c1 + 2.0 * c3 - c4) * (2.0 * c1 + 3.0 * c2 + c3 + c4)) / denom_a2
        if abs(denom_a2) > 1e-30
        else float("nan")
    )

    # Cosmological vs local Newton constant
    G_cosmo_over_GN = (1.0 - 0.5 * c14) / (1.0 + 0.5 * (c13 + 3.0 * c2))

    # Cerenkov constraint (Elliott, Moore & Stoica 2005): require cV2 >= 1 and cS2 >= 1 (or ultra-small coupling)
    # GW170817: |cT - 1| < 1e-15; Binary pulsars: |alpha_1| < 4e-5; Solar spin: |alpha_2| < 2e-9; BBN: |G_c/G_N - 1| < 0.10
    return {
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "c4": c4,
        "c13": c13,
        "c14": c14,
        "cT2": cT2,
        "cV2": cV2,
        "cS2": cS2,
        "no_ghost_T": no_ghost_T,
        "no_ghost_V": no_ghost_V,
        "no_ghost_S": no_ghost_S,
        "no_cherenkov": bool(cT2 >= 1.0 - 1e-15 and cV2 >= 1.0 - 1e-12 and cS2 >= 1.0 - 1e-12),
        "alpha_1": alpha_1,
        "alpha_2": alpha_2,
        "G_cosmo_over_GN": G_cosmo_over_GN,
        "pass_GW170817": bool(abs(math.sqrt(max(cT2, 0.0)) - 1.0) < 1e-15),
        "pass_alpha1": bool(abs(alpha_1) < 4.0e-5),
        "pass_alpha2": bool(abs(alpha_2) < 2.0e-9),
        "pass_BBN": bool(abs(G_cosmo_over_GN - 1.0) < 0.10),
        "ALL_AETHER_BOUNDS_PASS": bool(
            no_ghost_T
            and no_ghost_V
            and no_ghost_S
            and abs(math.sqrt(max(cT2, 0.0)) - 1.0) < 1e-15
            and abs(alpha_1) < 4.0e-5
            and abs(alpha_2) < 2.0e-9
            and abs(G_cosmo_over_GN - 1.0) < 0.10
            and cV2 >= 1.0 - 1e-12
            and cS2 >= 1.0 - 1e-12
        ),
    }
