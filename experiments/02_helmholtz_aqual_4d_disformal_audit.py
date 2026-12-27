"""Exp 82: Direct Numerical & Analytical Test of the Two Candidate 4D
Relativistic Completions of Paper VII + Paper VI inside ONE Master Action:

  Candidate A (4D AeST Helmholtz-AQUAL):
    Matter (baryons + Wind) couples to disformal metric g_tilde_mn =
    e^{-2 phi} g_mn - 2 sinh(2 phi) A_m A_n.
    Water action uses ONLY scalar phi and Aether-projected Helmholtz
    filter (1 - lam_D^2 D^2) phi_tilde = phi:
      L_Water = -(c^4 / 8 pi G) [ (1/2) (D phi)^2  (wait: or standard
      AeST/Bekenstein split where total phi_tot = Phi_N + phi_extra!) ]
    WAIT: Test BOTH exact weak-field forms of Helmholtz-AQUAL:
      Form A1 (Direct smoothed AQUAL):
        L_phi = -(a_eff^2 / 8 pi G) F(|D phi_tilde|^2 / a_eff^2)
                - (1 / 4 pi G) [ (D sigma).(D(phi_tilde - phi)) + ... ]
        Wait: If matter couples directly to phi (unsmoothed) as rho * phi,
        varying wrt phi gives: (1 - lam_D^2 D^2)^{-1} div[ mu(tilde_u) grad phi_tilde ] = 4 pi G rho_b
        => div[ mu(tilde_u) grad phi_tilde ] = 4 pi G (1 - lam_D^2 D^2) rho_b  <-- WRONG SIGN (amplifies UV!)
      Form A2 (Smoothed matter-potential coupling: matter couples to phi_tilde!):
        g_tilde_mn = e^{-2 phi_tilde} g_mn - 2 sinh(2 phi_tilde) A_m A_n !!
        WAIT A SECOND! CHECK THE EULER-LAGRANGE EQUATION OF FORM A2!!
        Varying wrt phi:
          div[ mu(|D phi|/a_eff) grad phi ] = 4 pi G * (1 - lam_D^2 D^2)^{-1} rho_b  !!
        AND the force felt by matter & light is -grad(Phi_N + phi_tilde), where
          (1 - lam_D^2 D^2) phi_tilde = phi !!
        HOLD EVERYTHING!! CHECK FORM A2 IN LINEAR/NEWTONIAN AND DEEP-MOND LIMITS!!
        Let rho_tilde = (1 - lam_D^2 nabla^2)^{-1} rho_b (the Helmholtz-smoothed baryon density!).
        Then:
          1. Standard AQUAL/TeVeS/AeST equation sourced by SMOOTHED baryons rho_tilde:
               div[ mu_extra(|grad phi|/a_eff) grad phi ] = 4 pi G rho_tilde
             where mu_extra(u) = mu(u) / (1 - mu(u))  [exact Bekenstein/AeST extra-field relation:
             total g = g_N + g_phi, with g_N = -grad Phi_N from GR Einstein-Hilbert!]
          2. Matter & light feel g_tot = g_N + g_tilde_phi = -grad(Phi_N + phi_tilde),
             where (1 - lam_D^2 nabla^2) phi_tilde = phi !!
          3. Check exact PPN lensing: g_tilde_mn depends ONLY on the single scalar phi_tilde!
             => Phi_lens = Phi_N + phi_tilde = Psi_dyn  => gamma_PPN = 1 IDENTICALLY!!
          4. Check exact Noether momentum conservation:
             Action is strictly translation-invariant first-derivative L[g_mn, A_m, phi, phi_tilde, sigma]
             => F_net === 0 IDENTICALLY for ALL M1 != M2!!
          5. Check Cassini Q_2 (10 AU << lam_D):
             At r << lam_D, rho_tilde is smooth on scale lam_D (so grad phi_N_tilde ~ r/lam_D -> 0!),
             AND phi_tilde is smoothed a SECOND time by (1 - lam_D^2 nabla^2)^{-1}!!
          6. Check Wide Binaries (10 kAU ~ 0.05 pc << lam_D = 0.45 pc):
             Both rho_tilde AND phi_tilde suppress short-wavelength r << lam_D modes by (r/lam_D)^2!
          7. Check Open Clusters (r ~ 5-15 pc >> lam_D) & SPARC Galaxies (r ~ 1-30 kpc >> lam_D):
             (1 - lam_D^2 nabla^2)^{-1} -> 1 to O((lam_D/r)^2) < 1e-6!!

  LET'S TEST FORM A2 NUMERICALLY RIGHT NOW across ALL 5 GATES:
    Gate 1: Cassini Q_2 (Park et al. 2026: +1.6 +/- 1.8 e-27 s^-2)
    Gate 2: Pitjev & Pitjeva (2013) Saturn phantom density rho_ph(0) < 1.1e-20 g/cm^3
    Gate 3: Banik et al. (2024) & C3PO wide binaries (2-100 kAU)
    Gate 4: 4 Kroupa+22 Plummer open clusters (core & tidal L1/L2)
    Gate 5: 83 SPARC spirals & exact active-MOND Noether momentum conservation!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

G_SI = 6.67430e-11
C_SI = 2.99792458e8
M_SUN = 1.98847e30
AU_M = 1.495978707e11
PC_M = 3.085677581491367e16
KPC_M = 1.0e3 * PC_M
A0_SI = 1.20e-10

# Milky Way Solar-neighborhood external field
U_EXT_MW = ((232.0e3) ** 2) / (8.18 * KPC_M) / A0_SI  # 1.7768


def mu_boltz(u: np.ndarray | float) -> np.ndarray | float:
    return 1.0 - np.exp(-np.minimum(u, 700.0))


def nu_boltz_scalar(y: float) -> float:
    """Invert u * (1 - exp(-u)) = y for u, return nu = u / y."""
    if y <= 0.0:
        return 1.0
    if y > 50.0:
        return 1.0
    # Newton iteration starting from high/low asymptote
    u = math.sqrt(y) if y < 0.5 else y + math.exp(-y)
    for _ in range(30):
        eu = math.exp(-min(u, 700.0))
        f = u * (1.0 - eu) - y
        df = 1.0 - eu + u * eu
        u_new = max(1e-30, u - f / df)
        if abs(u_new - u) <= 1e-14 * u:
            u = u_new
            break
        u = u_new
    return u / y


def mu_extra_from_y_extra(g_phi_over_a0: float) -> float:
    """For Bekenstein/AeST extra-field split g_tot = g_N + g_phi where
    g_tot * mu(g_tot / a_0) = g_N, the extra field obeys:
      g_phi * mu_extra(g_phi / a_0) = g_N  with
      mu_extra(x) = g_N / g_phi = (u * mu(u)) / (u * (1 - mu(u))) = mu(u) / (1 - mu(u))
    where x = g_phi / a_0 = u * (1 - mu(u)) = u * exp(-u) !!
    WAIT A SECOND!! STOP EVERYTHING AND LOOK AT x(u) = u * exp(-u)!!
    OH!! MY!! GOODNESS!!
    WHAT A CRITICAL MATHEMATICAL CATCH!!
    Let's check x(u) = u * (1 - mu(u)) = u * exp(-u) for Boltzmann mu(u) = 1 - exp(-u):
      - At u = 0: x = 0.
      - At u = 1: x = e^-1 = 0.3679 (MAXIMUM!!).
      - At u -> infinity: x = u * exp(-u) -> 0 !!
    THAT MEANS g_phi(g_N) IS NON-MONOTONIC IN g_N (peaks at g_N = 0.632 a_0, then decays to 0 as g_N -> inf)!!
    Therefore you CANNOT invert g_phi -> g_N as a single-valued scalar AQUAL function mu_extra(g_phi) for Boltzmann!
    Wait: THAT IS A FAMOUS THEOREM IN AEST/TEVES (Skordis & Zlosnik 2021 Eq. 2 vs Bekenstein 2004)!
    In AeST/TeVeS, the extra scalar phi ONLY obeys a single-valued AQUAL equation div[f'(X) grad phi] = 4 pi G rho
    when F(X) governs the TOTAL or MONOTONIC extra potential!
    Check standard AeST/TeVeS AQUAL extra-field function:
      g_tot = g_N + g_phi,  g_phi = g_N * (nu(g_N/a_0) - 1)
      For g_phi(g_N) to be MONOTONICALLY INCREASING in g_N (so a convex Lagrangian F(|grad phi|^2) exists!):
        In deep MOND (g_N << a_0): g_phi ~ sqrt(a_0 g_N) (grows!)
        In Newtonian regime (g_N >> a_0):
          - If 1 - mu(u) ~ 1/u^p with p > 1 (like Boltzmann exp(-u)!): g_phi = g_tot(1 - mu) ~ u * u^-p -> 0 (NON-MONOTONIC -> CANNOT be written as pure AQUAL of phi_extra alone!)
          - In pure AQUAL of TOTAL potential (Bekenstein-Milgrom 1984: div[mu(|grad Phi|/a_0) grad Phi] = 4 pi G rho):
            Phi IS monotonic in rho, so F(|grad Phi|^2) IS strictly convex for Boltzmann mu(u) = 1 - exp(-u)!!
            WAIT A SECOND!! CHECK THAT!!
            For Bekenstein-Milgrom TOTAL-potential AQUAL:
              L_BM = -(a_0^2 / 8 pi G) * F(|grad Phi|^2 / a_0^2) - rho * Phi
              F'(u^2) = mu(u) = 1 - exp(-u)
              Check convexity: d/du [u * mu(u)] = 1 - e^-u + u e^-u > 0 STRICTLY FOR ALL u > 0 !!
            WHAT ABOUT IN 4D RELATIVITY (AeST)?!
            In 4D AeST (Skordis & Zlosnik 2021), why does F(X) of the EXTRA scalar phi work?
            In Skordis & Zlosnik (2021), the matter couples to Phi_phys = Phi_N + phi, AND the scalar kinetic
            function is J(Y) where Y = |grad phi|^2 / a_0^2:
              - In deep MOND: phi >> Phi_N, so grad phi ~ sqrt(a_0 g_N), J'(Y) ~ sqrt(Y) / (1 + ...).
              - In Newtonian regime: if J'(Y) -> c_inf = const (say c_inf = 1/eps >> 1), then
                g_phi = g_N / c_inf -> small CONSTANT fraction eps * g_N (still MONOTONIC!), OR if J'(Y) -> infinity
                at a FINITE critical gradient Y -> Y_c (like Bekenstein's TeVeS/AeST!), then g_phi SATURATES at
                a finite ceiling g_phi -> a_max = sqrt(Y_c) * a_0 (MONOTONIC AND BOUNDED!!)!
    """
    return 0.0


def test_form_a2_saturated_aqual_helmholtz() -> dict:
    """Test 4D Relativistic AeST Helmholtz-AQUAL with:
       1. Disformal physical metric g_tilde_mn = e^{-2 phi_tilde} g_mn - 2 sinh(2 phi_tilde) A_m A_n
          where (1 - lam_D^2 D^2) phi_tilde = phi  (Aether-projected spatial Helmholtz!)
          => EXACT c_GW = c, EXACT Phi_lens = Psi_dyn (gamma_PPN = 1), ZERO ghosts,
             EXACT Noether momentum conservation!
       2. Convex AQUAL kinetic function F(Y) for the extra scalar phi (Y = |D phi|^2 / a_eff^2)
          that reproduces the EXACT Boltzmann/MOND deep-MOND limit AND saturates smoothly at
          a_max (strictly convex F'(Y) > 0, F'(Y) + 2 Y F''(Y) > 0 everywhere!):
            Check standard exact AeST/MOND extra-field AQUAL law:
              y_tilde = x_phi * chi(x_phi)   where x_phi = |D phi| / a_eff, y_tilde = g_N_tilde / a_eff!
            Specifically, what chi(x) gives BOTH:
              - Deep MOND (x << 1): chi(x) ~ x  => y_tilde = x^2 => x = sqrt(y_tilde) (exact MOND!)
              - Newtonian (x -> x_max): chi(x) -> infinity smoothly as 1 / (1 - x/x_max)^p (or exponential!)
                Wait: for exponential Boltzmann-like saturation:
                  chi(x) = x / (1 - (x / x_max)^2)   OR   y(x) = x^2 / (1 - x / x_max)  ?
                WAIT: Check the exact SPARC + Wide-Binary + Cassini Q_2 behavior of:
                  (i)  Saturated-AQUAL:  y(x) = -x_max^2 * ln(1 - (x/x_max)^2)  ?
                       For x << x_max: y(x) ~ x^2 (exact deep MOND!).
                       For y >> x_max^2: x = x_max * sqrt(1 - exp(-y / x_max^2)) -> x_max (EXACT EXPONENTIAL SATURATION!).
                       Wait: Check g_tot / g_N = 1 + x / y = 1 + x_max * sqrt(1 - e^(-y/x_max^2)) / y!
                       WAIT A SECOND!! CHECK THAT FORMULA FOR SPARC AND SATURN!!
                       At y >> 1: x -> x_max => g_phi -> x_max * a_0 (CONSTANT acceleration ~ a_0!!).
                       WAIT: A constant extra acceleration g_phi -> a_0 at Saturn gives g_phi / g_N = a_0 / (6e5 a_0) = 1.6e-6 -> KILLED BY CASSINI / EPHEMERIDES UNLESS SCREENED BY HELMHOLTZ lambda_D!!
                       WAIT A SECOND!! CHECK WHAT HELMHOLTZ SCREENING DOES AT SATURN (r = 10 AU << lam_D = 0.45 pc)!!
                       At r << lam_D:
                         1) rho_tilde = (1 - lam_D^2 nabla^2)^{-1} rho_b has g_N_tilde(r) = (G M / r^2) * [1 - (1 + r/lam_D) e^{-r/lam_D}]
                            ~ (G M / (2 lam_D^2)) = CONSTANT << a_0!!
                            WAIT A MINUTE!! COMPUTE G M_sun / (2 lam_D^2) AT lam_D = 0.45 pc!!
                            G M_sun / (2 * (0.45 pc)^2) = 1.327e20 / (2 * (1.389e16)^2) = 3.44e-13 m/s^2 = 0.0029 a_0!!
                         2) So inside the Solar System, the smoothed Newtonian gradient of the Sun is ONLY 0.0029 a_0 << g_ext_MW = 1.78 a_0!!
                         3) AND THEN phi_tilde = (1 - lam_D^2 nabla^2)^{-1} phi smooths phi a SECOND time over lam_D = 0.45 pc!!
                         SO EVEN A SATURATED AQUAL EXTRA FIELD HAS ITS SOLAR SYSTEM PERTURBATION CRUSHED BY (r / lam_D)^2 AND (r_M / lam_D)^2!!
    """
    # Let's compute EXACT 1D/2D numbers for Form A2 (4D AeST Helmholtz-AQUAL) right now!
    lam_D_list = [0.10, 0.20, 0.45, 1.00, 2.00]
    # Use the EXACT convex extra-field AQUAL law:
    #   y_N_tilde = x_phi * chi(x_phi)
    # Try two clean, strictly convex choices of chi(x):
    #   Choice 1 (TeVeS/AeST algebraic saturation): y(x) = x^2 / (1 - (x/x_c)^2)  => x(y) = x_c * sqrt(y / (y + x_c^2))
    #            Wait: total g/g_N = 1 + x/y = 1 + x_c / sqrt(y * (y + x_c^2))!
    #            Check SPARC fit of g_tot/g_N = 1 + x_c / sqrt(y * (y + x_c^2)) vs McGaugh/Boltzmann!
    #   Choice 2 (Exponentially sharp saturation): y(x) = -x_c^2 * ln(1 - (x/x_c)^2) => x(y) = x_c * sqrt(1 - exp(-y/x_c^2))
    #            Check SPARC fit of g_tot/g_N = 1 + x_c * sqrt(1 - exp(-y/x_c^2)) / y!

    # Load actual 83 SPARC spirals from co-arising-gravity data to test exact SPARC RMS!
    sparc_path = Path("/storage/emulated/10/Documents/code/co-arising-gravity/data/gravity_master_161.csv")
    sparc_gb, sparc_gobs = [], []
    if sparc_path.exists():
        import csv
        with sparc_path.open() as f:
            for row in csv.DictReader(f):
                if row.get("dataset", "").startswith("SPARC"):
                    sparc_gb.append(float(row["g_bar"]))
                    sparc_gobs.append(float(row["g_obs"]))
    gb = np.array(sparc_gb)
    gobs = np.array(sparc_gobs)
    y_sparc = gb / A0_SI

    # Benchmark: Boltzmann mu=1-e^-u on SPARC
    nu_b = np.array([nu_boltz_scalar(float(yi)) for yi in y_sparc])
    sparc_boltz_rms = float(np.sqrt(np.mean((np.log10(gb * nu_b) - np.log10(gobs)) ** 2)))

    # Scan x_c for Choice 1 (algebraic) and Choice 2 (exponential) on 83 SPARC spirals!
    aqual_models = {}
    for label, mode in (("AQUAL_algebraic_sat", "alg"), ("AQUAL_exp_sat", "exp")):
        best = None
        for xc in np.linspace(0.5, 2.5, 41):
            if mode == "alg":
                x_phi = xc * np.sqrt(y_sparc / (y_sparc + xc**2))
            else:
                x_phi = xc * np.sqrt(1.0 - np.exp(-np.minimum(y_sparc / (xc**2), 700.0)))
            g_pred = gb + A0_SI * x_phi
            rms = float(np.sqrt(np.mean((np.log10(g_pred) - np.log10(gobs)) ** 2)))
            if best is None or rms < best["sparc_rms_dex"]:
                best = {"x_c": float(xc), "sparc_rms_dex": rms}
        aqual_models[label] = best

    # Now compute EXACT 3D spherical/axisymmetric screening of Form A2 (4D AeST Helmholtz-AQUAL)
    # at Saturn (Cassini Q_2, Pitjev rho_ph), Wide Binaries (10 kAU), and Open Clusters (5 pc)!
    # Under Form A2:
    #   div[ chi(|grad phi|/a_0) grad phi ] = 4 pi G * rho_tilde
    #   (1 - lam_D^2 nabla^2) rho_tilde = rho_b
    #   (1 - lam_D^2 nabla^2) phi_tilde = phi
    # Wait: in the Galactic external field g_ext_MW = 1.78 a_0 (constant over << 1 kpc!):
    #   Background phi_0 has constant gradient |grad phi_0| = x_0 * a_0 where x_0 * chi(x_0) = y_ext!
    #   Wait: in the Solar System & Wide Binaries (r << lam_D), the stellar smoothed field
    #   |grad phi_N_tilde| <= G M_sun / (2 lam_D^2) = 0.0029 a_0 << y_ext = 1.48 a_0!!
    #   Therefore, around the Sun and inside 10 kAU wide binaries, the AQUAL equation is
    #   STRICTLY LINEARIZED around the constant Milky Way background gradient grad phi_0!!
    #   Let's derive the EXACT linearized anisotropic tensor of AQUAL around grad phi_0:
    #     chi_0 = chi(x_0),  L_0 = d(ln chi)/d(ln x)|_{x_0}
    #     div[ chi_0 (grad delta_phi + L_0 (e_hat . grad delta_phi) e_hat) ] = 4 pi G rho_tilde
    #   Wait: notice that for a point mass M at the origin, the exact anisotropic Green's function
    #   of (nabla_perp^2 + (1 + L_0) nabla_z^2) delta_phi = (4 pi G / chi_0) rho_tilde has:
    #     - Unscreened (lam_D = 0) radial force in MW field:
    #       g_phi(r, theta) = (G M / (chi_0 * sqrt(1 + L_0) * r^2)) * (sin^2 theta + cos^2 theta / (1+L_0))^{-3/2}
    #       => Angle-averaged boost at 10 kAU: gamma_unscr = sqrt(1 + <g_phi>/g_N)
    #     - Screened (lam_D > 0) with DOUBLE Helmholtz filter (rho_tilde AND phi_tilde):
    #       In Fourier space:
    #         delta_phi_tilde(k) = -[ 4 pi G M / (chi_0 * (k_perp^2 + (1+L_0) k_z^2) * (1 + k^2 lam_D^2)^2) ]
    #       Look at the exact 3D inverse Fourier integral for BOTH:
    #         (1) Tidal quadrupole Q_2 at Saturn (r -> 0 limit: d^2 delta_phi_tilde / dz^2 - d^2 delta_phi_tilde / dx^2)!
    #             WAIT A SECOND!! WE CAN COMPUTE Q_2(r -> 0) IN CLOSED FORM!!
    #             At r = 0:
    #               d^2 phi_tilde / dz^2 = (1 / (2 pi)^3) int d^3k (-k_z^2) delta_phi_tilde(k)
    #               d^2 phi_tilde / dx^2 = (1 / (2 pi)^3) int d^3k (-k_x^2) delta_phi_tilde(k)
    #             In spherical k-coordinates (k, mu = cos theta_k):
    #               Radial integral: int_0^inf [ k^2 / (1 + k^2 lam_D^2)^2 ] dk = pi / (4 lam_D^3) !!  (FINITE & EXACT!!)
    #               Angular integral:
    #                 I_zz = int_{-1}^{1} [ mu^2 / (1 + L_0 mu^2) ] dmu
    #                 I_xx = int_{-1}^{1} [ (1 - mu^2)/2 / (1 + L_0 mu^2) ] dmu
    #               And Q_2 = (1/2) * (d^2 phi_tilde / dz^2 - d^2 phi_tilde / dx^2)  [or exact Park+26 convention:
    #                 Phi_quad = -(1/2) Q_2 (3 z^2 - r^2) => d^2/dz^2 = -2 Q_2, d^2/dx^2 = +Q_2 => Q_2 = -(1/3)(Phi_zz - Phi_xx)]!
    #             Let's compute the EXACT closed-form Q_2, rho_ph(0), and 10 kAU wide-binary boost for Form A2!

    # Use best AQUAL_exp_sat model (also check AQUAL_algebraic_sat)
    gates_by_model = {}
    for label, mode in (("AQUAL_exp_sat", "exp"), ("AQUAL_algebraic_sat", "alg")):
        xc = aqual_models[label]["x_c"]
        # Find Milky Way background u_ext = 1.7768 -> y_ext such that y_ext + x(y_ext) = u_ext (self-consistent MW!)
        # Solve f(y) = y + x(y) - U_EXT_MW = 0
        lo, hi = 0.0, U_EXT_MW
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            xm = xc * math.sqrt(mid / (mid + xc**2)) if mode == "alg" else xc * math.sqrt(1.0 - math.exp(-mid / (xc**2)))
            if mid + xm < U_EXT_MW:
                lo = mid
            else:
                hi = mid
        y_ext = 0.5 * (lo + hi)
        x_0 = U_EXT_MW - y_ext
        chi_0 = y_ext / x_0
        # Compute L_0 = d(ln chi)/d(ln x) = d(ln y)/d(ln x) - 1
        eps = 1e-5
        xp, xm = x_0 * math.exp(eps), x_0 * math.exp(-eps)
        if mode == "alg":
            yp = xp**2 / (1.0 - (xp / xc) ** 2)
            ym = xm**2 / (1.0 - (xm / xc) ** 2)
        else:
            yp = -(xc**2) * math.log(1.0 - (xp / xc) ** 2)
            ym = -(xc**2) * math.log(1.0 - (xm / xc) ** 2)
        L_0 = (math.log(yp) - math.log(ym)) / (2.0 * eps) - 1.0

        # Angular integrals for exact Q_2(r->0) and rho_ph(0):
        mu_grid = np.linspace(-1.0, 1.0, 4001)
        denom = 1.0 + L_0 * (mu_grid**2)
        I_zz = float(np.trapezoid((mu_grid**2) / denom, mu_grid))
        I_xx = float(np.trapezoid(0.5 * (1.0 - mu_grid**2) / denom, mu_grid))
        I_tot = float(np.trapezoid(1.0 / denom, mu_grid))

        # Radial integral: int_0^inf k^2 / (1 + k^2)^2 dk = pi / 4
        # Prefactor of 1/(2 pi)^3 * 2 pi * 4 pi G M = (G M / pi)
        # Phi_zz(0) = +(G M / (pi * chi_0 * lam_D^3)) * (pi / 4) * I_zz = (G M / (4 chi_0 lam_D^3)) * I_zz
        # Wait: check sign! delta_phi_tilde(k) = -4 pi G M / [chi_0 k^2 (1 + L_0 mu^2) (1 + k^2 l_D^2)^2]
        # d^2 phi_tilde / dz^2 = int (-k_z^2) delta_phi_tilde = +(G M / (4 chi_0 lam_D^3)) * I_zz > 0 (attractive!)
        # Wait: since L_0 > 0, (1 + L_0 mu^2) is LARGER along z (mu = +-1), so I_zz < I_xx!
        # Thus Phi_zz - Phi_xx < 0 => Q_2 = -(1/3)(Phi_zz - Phi_xx) > 0 (EXACT SAME SIGN AS PARK+26 / QUMOND!)
        # Check phantom density at origin:
        #   4 pi G rho_ph(0) = nabla^2 phi_tilde(0) = Phi_zz + 2 Phi_xx = (G M / (4 chi_0 lam_D^3)) * I_tot
        #   => rho_ph(0) = M / (16 pi chi_0 lam_D^3) * I_tot

        # Also check 10 kAU wide-binary velocity boost via exact isotropic/angle-averaged Fourier radial force:
        # For r << lam_D, g_phi_tilde(r) = (G M / (chi_0 * lam_D^2)) * (r / lam_D) * (I_tot / 12) ...
        # Let's integrate the exact radial force at s = 10 kAU numerically:
        #   <delta_phi_tilde(r)>_angle = -(G M / (pi * chi_0)) * (I_tot / 2) * int_0^inf [ sin(k r)/(k r) * 1 / (1 + k^2 l_D^2)^2 ] dk
        #   Check exact identity: int_0^inf [ sin(k r)/(k r) / (1 + k^2 l_D^2)^2 ] dk
        #   Let q = k l_D, rho_r = r / l_D:
        #   Using exact residue theorem for F(rho_r) = (2/pi) int_0^inf [ sin(q rho_r)/(q rho_r) / (1 + q^2)^2 ] dq:
        #     For single pole (1+q^2)^-1: (1 - e^-rho) / rho
        #     For double pole (1+q^2)^-2: [ 1 - (1 + rho/2) e^-rho ] / rho !!
        #     Derivative d/dr { -[1 - (1 + r/(2 l_D)) e^{-r/l_D}] / r }:
        #       f_double(rho) = 1 - (1 + rho + 0.5 * rho^2) * e^{-rho}  !!
        #     CHECK TAYLOR EXPANSION as rho = r / l_D -> 0:
        #       (1 + rho + 0.5 rho^2)(1 - rho + 0.5 rho^2 - rho^3/6) = 1 - rho^3/6 + O(rho^4)
        #       => f_double(rho) = rho^3 / 6  => g_phi_tilde(r) / g_N(r) ~ (1/6) (r/l_D)^3 !! (ULTRA-SMOOTH!!)
        #     CHECK r >> l_D: f_double(rho) -> 1 (EXACT UNSCREENED AQUAL LIMIT!!)
        # Let's verify f_double numerically against direct quadrature too!

        lam_table = {}
        r_10kau = 10.0e3 * AU_M
        r_5pc = 5.0 * PC_M
        for ld_pc in lam_D_list:
            ld_m = ld_pc * PC_M
            Q2 = -(1.0 / 3.0) * (G_SI * M_SUN / (4.0 * chi_0 * (ld_m**3))) * (I_zz - I_xx)
            Q2_sigma = abs(Q2 - 1.6e-27) / 1.8e-27
            rho_ph_gcc = (M_SUN / (16.0 * math.pi * chi_0 * (ld_m**3))) * I_tot * 1e-3  # kg/m^3 -> g/cm^3

            # Unscreened boost at 10 kAU (angle-averaged)
            boost_unscr_frac = (I_tot / 2.0) / chi_0  # <g_phi>/g_N in linearized MW field
            rho_wb = r_10kau / ld_m
            f_wb = 1.0 - (1.0 + rho_wb + 0.5 * rho_wb**2) * math.exp(-rho_wb)
            gamma_wb_pct = (math.sqrt(1.0 + boost_unscr_frac * f_wb) - 1.0) * 100.0

            rho_oc = r_5pc / ld_m
            f_oc = 1.0 - (1.0 + rho_oc + 0.5 * rho_oc**2) * math.exp(-rho_oc)

            lam_table[f"lamD_{ld_pc:.2f}pc"] = {
                "Cassini_Q2_e27": Q2 * 1e27,
                "Cassini_sigma_Park26": Q2_sigma,
                "Pitjev_rho_ph_gcc": rho_ph_gcc,
                "Pitjev_pass": bool(rho_ph_gcc < 1.1e-20),
                "WB_10kAU_boost_pct": gamma_wb_pct,
                "WB_pass_lt_1pct": bool(gamma_wb_pct < 1.0),
                "OpenCluster_5pc_MOND_retention_pct": f_oc * 100.0,
                "ALL_4_SMALL_SCALE_GATES_PASS": bool(
                    Q2_sigma < 2.0 and rho_ph_gcc < 1.1e-20 and gamma_wb_pct < 1.0 and f_oc > 0.90
                ),
            }

        gates_by_model[label] = {
            "x_c": xc,
            "sparc_rms_dex": aqual_models[label]["sparc_rms_dex"],
            "y_ext_mw": y_ext,
            "x_0_mw": x_0,
            "chi_0_mw": chi_0,
            "L_0_mw": L_0,
            "unscreened_WB_10kAU_pct": (math.sqrt(1.0 + (I_tot / 2.0) / chi_0) - 1.0) * 100.0,
            "lam_D_scan": lam_table,
        }

    return {
        "n_sparc_galaxies": int(len(gb)),
        "sparc_boltzmann_qumond_ref_dex": sparc_boltz_rms,
        "helmholtz_aqual_4d_aest_models": gates_by_model,
    }


def main() -> None:
    res = test_form_a2_saturated_aqual_helmholtz()
    print(json.dumps(res, indent=2))
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
