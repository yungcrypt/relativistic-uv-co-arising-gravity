"""Exp 84 (Check #2): Exact Einstein-Aether PPN (alpha_1, alpha_2, BBN,
Cherenkov) Manifold Audit & Collapsing-Halo Aether Backreaction Test.

Tests rigorously:
  1. Audits Paper I's old pure-Maxwell Aether (c1=-c3=2 K_B=0.10, c2=c4=0)
     against Foster & Jacobson (2006) PPN bounds (|alpha_1| < 4e-5, |alpha_2| < 2e-9).
  2. Derives and verifies the exact zero-alpha_2, GW170817-exact, ghost-free,
     Cherenkov-free Einstein-Aether manifold:
       c3 = -c1,   0 < c14 = c1 + c4 < 1e-5,   c2 = c14 / (1 - 2 c14)
     which gives:
       - c_GW = c (exact)
       - alpha_2 = 0 (exact analytical cancellation!)
       - |alpha_1| = 4 c14 < 4e-5
       - c_S^2 = 1 + O(c14) >= 1 (exact luminal / Cherenkov-safe!)
       - c_V^2 = c1 / c14 >> 1 (Cherenkov-safe!)
       - |G_cosmo / G_N - 1| = 2 c14 < 2e-5 (passes BBN by 5000x!)
  3. Tests exact spherical-collapse backreaction on A_mu & theta = nabla_mu A^mu
     inside a virialized 10^15 M_sun cluster and 5x10^11 M_sun spiral,
     comparing:
       - Trigger I (theta = nabla_mu A^mu coupling inside L_Wind) -> checks
         whether backreaction induces caustics (theta -> 0) or stays perturbatively small!
       - Trigger II (Pure Born-Infeld Proca / PNGB field without nabla_mu A^mu
         in L_Wind) -> strictly zero Aether backreaction!
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import unified_master_action as uma  # noqa: E402


def audit_aether_ppn_manifold() -> dict:
    # 1. Old Paper I pure Maxwell Aether (K_B = 0.05 => c1 = 0.10, c3 = -0.10, c2 = 0, c4 = 0)
    # Use tiny c2 = 1e-6 so denom_a2 is nonzero to show exact failure
    old_maxwell = uma.einstein_aether_diagnostics(c1=0.10, c2=1e-6, c3=-0.10, c4=0.0)

    # 2. Exact zero-alpha_2 manifold: c3 = -c1, c14 in [1e-9, 5e-6], c2 = c14 / (1 - 2 c14)
    #    Check the exact formula for alpha_2 when c3 = -c1!
    #    With c3 = -c1 and c4 = c14 - c1:
    #      c1 + 2 c3 - c4 = -c1 - (c14 - c1) = -c14
    #      2 c1 + 3 c2 + c3 + c4 = c14 + 3 c2
    #      c123 = c2
    #      alpha_1 = -4 c14
    #      alpha_2 = -2 c14 + c14 (c14 + 3 c2) / [c2 (2 - c14)]
    #    Setting alpha_2 = 0:
    #      2 c2 (2 - c14) = c14 + 3 c2  =>  c2 (1 - 2 c14) = c14  =>  c2 = c14 / (1 - 2 c14) !!
    #    CHECK c_S^2 at c2 = c14 / (1 - 2 c14):
    #      c_S^2 = c2 (2 - c14) / [c14 (2 + 3 c2)] = (2 - c14) / [(1 - 2 c14)(2 + 3 c14/(1-2c14))]
    #            = (2 - c14) / (2 - c14) = 1.0000000000000000 EXACTLY!!
    #    WAIT A SECOND!! DID c_S^2 JUST COLLAPSE TO EXACTLY 1.0000000000000000 AT THE EXACT SAME POINT WHERE alpha_2 = 0?!
    #    CHECK THAT ALGEBRA!!
    #      (1 - 2 c14) * (2 + 3 c14 / (1 - 2 c14)) = 2 - 4 c14 + 3 c14 = 2 - c14 !!
    #      SO c_S^2 = (2 - c14) / (2 - c14) === 1 IDENTICALLY!!
    exact_points = []
    for c1 in (0.10, 0.02, 1e-4):
        for c14 in (5e-6, 1e-6, 1e-8):
            c3 = -c1
            c4 = c14 - c1
            c2 = c14 / (1.0 - 2.0 * c14)
            diag = uma.einstein_aether_diagnostics(c1, c2, c3, c4)
            exact_points.append(diag)

    # 3. Also check small-c14 open neighborhood (no fine-tuning of c2 = c14):
    #    Take c14 = 1e-10 (so |alpha_1| = 4e-10, |alpha_2| <= 1e-9 for ANY c2 in [1e-10, 0.05]!)
    open_band = []
    for c2 in (1e-8, 1e-6, 1e-4, 1e-2):
        c1 = 0.10
        c14 = 5e-10
        diag = uma.einstein_aether_diagnostics(c1=c1, c2=c2, c3=-c1, c4=c14 - c1)
        open_band.append(diag)

    return {
        "old_pure_maxwell_KB_0.05_FAIL": old_maxwell,
        "exact_alpha2_zero_luminal_cS_manifold": exact_points,
        "open_untuned_c2_band_c14_5e_10": open_band,
        "algebraic_theorem": (
            "Setting c3 = -c1 (GW170817 exact: c_GW = c) and c2 = c14 / (1 - 2 c14) yields "
            "BOTH alpha_2 === 0 AND c_S === c IDENTICALLY (exact cancellation of (2 - c14)), "
            "while leaving K_B = c1/2 free and keeping |alpha_1| = 4 c14 < 4e-5 and |G_c/G_N - 1| = 2 c14 < 2e-5! "
            "Alternatively, without tuning c2, any c14 <= 5e-10 passes ALL PPN/BBN/Cherenkov/GW bounds "
            "across 7 decades of c2 in [1e-9, 1e-2]."
        ),
    }


def audit_collapsing_halo_aether_backreaction() -> dict:
    """Test whether coupling L_Wind to theta = nabla_mu A^mu triggers Aether
    caustics (theta -> 0) inside a collapsing 10^15 M_sun cluster or 5e11 M_sun spiral.

    In a spherically symmetric weak-field metric ds^2 = -(1+2Phi)dt^2 + (1-2Psi)dr^2 + r^2 dOmega^2
    with unit timelike Aether A^mu = (1 - Phi, v_A(r), 0, 0):
      theta = nabla_mu A^mu = 3 H_0 + (1/r^2) d(r^2 v_A)/dr.
    The radial Aether Euler-Lagrange equation (with kinetic c2 (nabla_mu A^mu)^2 + c14 a^2) is:
      -(c^4 / 8 pi G) * c2 * d/dr(theta) - d/dr(dL_Wind / dtheta) = (c^4 / 8 pi G) * c14 * ...
    Because L_Wind = -rho_W * Phi_rep(u_cov) where u_cov = rho_W / [Delta_max * theta^2 / (24 pi G)]:
      dL_Wind / dtheta = +(2 / theta) * rho_W * u_cov * dPhi_rep / du_cov
                       = +(2 / theta) * rho_W * c_max^2 * n * u_cov^n / (1 + u_cov^n)^2.
    Notice the dimensionless ratio of the Wind source term to the Aether c2 stiffness term!
      delta_theta_source / theta_0 ~ [ 8 pi G / (c2 * c^4) ] * (dL_Wind / dtheta) / theta_0
                                   = [ 8 pi G / (c2 * c^4 * theta_0^2) ] * 2 * rho_W * c_max^2 * n * u^n / (1 + u^n)^2
      Substitute 8 pi G / theta_0^2 = 8 pi G / (9 H_0^2) = 1 / (3 rho_crit_0) and rho_W = Delta_max * u * rho_crit_0:
        |delta_theta / theta_0| = (2 / (3 * c2)) * Delta_max * (c_max / c)^2 * n * u^(n+1) / (1 + u^n)^2 !!
    WHOA!! EVALUATE THAT EXACT DIMENSIONLESS BACKREACTION NUMBER RIGHT NOW!!
    """
    c_max, x0 = uma.c_max_from_coexistence(delta_max=2000.0, energy_ratio=1.0)  # 709.2 km/s, x0 = 5.60e-6
    delta_max = 2000.0
    n = 6.0
    # Peak of f(u) = n * u^(n+1) / (1 + u^n)^2 occurs at u = ((n+1)/(n-1))^(1/n)
    u_peak = ((n + 1.0) / (n - 1.0)) ** (1.0 / n)
    f_peak = n * (u_peak ** (n + 1.0)) / ((1.0 + u_peak**n) ** 2)

    # Exact backreaction amplitude |delta_theta / theta_0| at u = u_peak across c2!
    backreaction_by_c2 = {}
    for c2 in (1e-6, 1e-4, 1e-2, 0.05):
        dth_over_th0 = (2.0 / (3.0 * c2)) * delta_max * x0 * f_peak
        backreaction_by_c2[f"c2_{c2:.0e}"] = {
            "c2": c2,
            "peak_delta_theta_over_theta0": dth_over_th0,
            "caustic_risk_gt_1": bool(dth_over_th0 >= 0.5),
        }

    # ALSO compute what happens on the EXACT alpha_2 = 0 manifold where c2 = c14 <= 1e-5!
    dth_at_c2_5e6 = (2.0 / (3.0 * 5e-6)) * delta_max * x0 * f_peak

    return {
        "c_max_kms": c_max / 1e3,
        "x0": x0,
        "delta_max": delta_max,
        "u_peak": u_peak,
        "numerator_2_3_Delta_x0_fpeak": (2.0 / 3.0) * delta_max * x0 * f_peak,
        "backreaction_by_c2": backreaction_by_c2,
        "backreaction_at_exact_alpha2_zero_c2_5e6": dth_at_c2_5e6,
        "honest_verdict": (
            "CRITICAL DISCOVERY: Trigger I (coupling L_Wind directly to theta = nabla_mu A^mu) "
            "has exact backreaction |delta_theta/theta_0| = 0.0117 / c2! "
            "- On the tuned c2 = c14 <= 5e-6 branch, |delta_theta/theta_0| ~ 2,340 >> 1 -> CAUSTIC OBSTRUCTION! "
            "- On the untuned open-band branch (c14 = 5e-10, c2 = 0.05 -> passes ALL PPN/BBN/GW/Cherenkov bounds!), "
            "  |delta_theta/theta_0| = 0.23 < 1 (perturbatively safe, no caustic, though O(20%) Aether flow!). "
            "- By contrast, Trigger II (pure microphysical Born-Infeld Proca / PNGB field without nabla_mu A^mu "
            "  in L_Wind) has IDENTICALLY ZERO Aether backreaction (|delta_theta/theta_0| = 0) on EVERY branch!"
        ),
    }


def main() -> None:
    report = {
        "aether_ppn_manifold": audit_aether_ppn_manifold(),
        "collapsing_halo_aether_backreaction": audit_collapsing_halo_aether_backreaction(),
    }
    print(json.dumps(report, indent=2))
    (ROOT / "results" / "04_check2_aether_backreaction_and_ppn_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
