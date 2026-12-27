"""Automated verification suite for Paper VIII:
Relativistic & UV Completion of the Co-Arising Gravitational Vacuum
(Checks #1, #2, and #3 + Exp 81-85).
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import unified_master_action as uma  # noqa: E402

RESULTS = ROOT / "results"


class TestPaper8RelativisticUVCompletion(unittest.TestCase):
    def test_01_zero_param_convex_aqual_monotonic_and_limits(self) -> None:
        # chi(x) = x/(1-x): strictly positive, strictly increasing, deep-MOND x = sqrt(y), high-y x -> 1
        self.assertAlmostEqual(uma.aqual_x_of_y(1e-8), 1e-4, delta=1e-7)
        self.assertGreater(uma.aqual_x_of_y(1e4), 0.9998)
        self.assertLess(uma.aqual_x_of_y(1e4), 1.0)
        for x in (0.01, 0.25, 0.5, 0.85, 0.99):
            self.assertGreater(uma.aqual_chi(x), 0.0)
            self.assertGreater(uma.aqual_dchi_dx(x), 0.0)

    def test_02_thermodynamic_coexistence_derives_cmax_and_pngb_lambda_d(self) -> None:
        c_max, x0 = uma.c_max_from_coexistence(delta_max=2000.0, energy_ratio=1.0)
        self.assertAlmostEqual(c_max / 1e3, 709.24, delta=1.0)
        self.assertAlmostEqual(x0, 5.597e-6, delta=5e-8)
        self.assertAlmostEqual(uma.LAMBDA_W_EV * 1e3, 0.801, delta=0.01)
        lam_pc = uma.lambda_d_from_pngb(f_w_gev=1.0e8)
        self.assertGreater(lam_pc, 0.10)
        self.assertLess(lam_pc, 1.0)

    def test_03_aether_exact_alpha2_zero_and_luminal_cS_theorem(self) -> None:
        # Old pure-Maxwell K_B=0.05 fails alpha_1
        old = uma.einstein_aether_diagnostics(0.10, 1e-6, -0.10, 0.0)
        self.assertFalse(old["pass_alpha1"])
        # Exact zero-alpha_2 manifold: c3 = -c1, c2 = c14 / (1 - 2 c14) => alpha_2 === 0 & c_S === c!
        c1, c14 = 0.02, 1.0e-6
        c2 = c14 / (1.0 - 2.0 * c14)
        d = uma.einstein_aether_diagnostics(c1=c1, c2=c2, c3=-c1, c4=c14 - c1)
        self.assertTrue(d["ALL_AETHER_BOUNDS_PASS"])
        self.assertLess(abs(d["alpha_2"]), 1e-15)
        self.assertAlmostEqual(d["cS2"], 1.0, places=11)
        self.assertEqual(d["cT2"], 1.0)

    def test_04_aether_open_band_passes_all_bounds_without_tuning_c2(self) -> None:
        # Open untuned band: c1 = 0.10, c3 = -0.10, c14 = 5e-10, c2 = 0.05
        d = uma.einstein_aether_diagnostics(c1=0.10, c2=0.05, c3=-0.10, c4=5e-10 - 0.10)
        self.assertTrue(d["ALL_AETHER_BOUNDS_PASS"])
        self.assertTrue(d["no_cherenkov"])
        self.assertLess(abs(d["alpha_1"]), 1e-8)
        self.assertLess(abs(d["alpha_2"]), 1e-9)

    def test_05_check1_3d_nonlinear_cassini_pitjev_and_noether_momentum(self) -> None:
        d = json.loads((RESULTS / "03_check1_nonlinear_2d_helmholtz_aqual_pde.json").read_text())
        c3 = d["cassini_and_pitjev_3d_nonlinear_exact"]
        self.assertTrue(c3["pass_Cassini_and_Pitjev"])
        self.assertLess(c3["Cassini_sigma_Park26"], 1.0)
        self.assertLess(c3["Pitjev_rho_ph_3d_nonlinear_gcc"], 1e-22)

        # 2D nonlinear 1 AU, Saturn, wide binaries, and 500 M_sun open cluster
        s2 = d["solar_system_and_wide_binaries_2d_nonlinear"]
        self.assertLess(s2["nonlinear_rel_res"], 1e-7)
        self.assertLess(s2["dg_over_gN_1AU"], 1e-15)
        self.assertLess(s2["dg_over_gN_Saturn"], 1e-12)
        self.assertLess(s2["wide_binary_scan"]["10kAU"]["vel_boost_pct"], 0.05)

        oc = d["open_cluster_500Msun_2d_nonlinear"]
        self.assertLess(oc["nonlinear_rel_res_scr"], 1e-9)
        self.assertGreater(oc["retention_5pc_pct"], 92.0)
        self.assertGreater(oc["retention_10pc_pct"], 98.0)

        # 3D nonlinear active-MOND Noether momentum at s = lam_D and s = 2 lam_D
        for key in ("s_eq_lamD_93kAU", "s_eq_2lamD_186kAU"):
            nm = d["active_mond_3d_nonlinear_noether"][key]
            self.assertTrue(nm["pass_exact_noether"])
            self.assertLess(nm["levels"][-1]["abs_Fnet_over_Fph"], 1e-9)
            # Monotonic convergence across N = 32 -> 48 -> 64
            self.assertLess(nm["levels"][2]["abs_Fnet_over_Fph"], nm["levels"][1]["abs_Fnet_over_Fph"])
            self.assertLess(nm["levels"][1]["abs_Fnet_over_Fph"], nm["levels"][0]["abs_Fnet_over_Fph"])

    def test_06_check2_aether_caustic_and_backreaction_audit(self) -> None:
        d = json.loads((RESULTS / "04_check2_aether_backreaction_and_ppn_audit.json").read_text())
        br = d["collapsing_halo_aether_backreaction"]
        # Tuned small-c2 branch has caustic risk; open c2=0.05 branch is perturbatively safe (< 0.5)
        self.assertTrue(br["backreaction_by_c2"]["c2_1e-06"]["caustic_risk_gt_1"])
        self.assertFalse(br["backreaction_by_c2"]["c2_5e-02"]["caustic_risk_gt_1"])
        self.assertLess(br["backreaction_by_c2"]["c2_5e-02"]["peak_delta_theta_over_theta0"], 0.30)

    def test_07_check3_born_infeld_proca_uv_lyman_alpha_and_bh_horizon(self) -> None:
        d = json.loads((RESULTS / "05_check3_uv_proca_pngb_and_bh_horizon.json").read_text())
        bi = d["born_infeld_proca_uv_and_lya"]
        # Absolute rho_max fails Lyman-alpha (Cosmic Dawn spike), while Aether-covariant p=3,6 clears 1.0000
        self.assertLess(bi["lyman_alpha_T2_z4p2"]["p6_absolute_rho_max"]["k_1hMpc"], 0.01)
        self.assertGreater(bi["lyman_alpha_T2_z4p2"]["p3_aether_covariant"]["k_5hMpc"], 0.9999)
        self.assertGreater(bi["lyman_alpha_T2_z4p2"]["p6_aether_covariant"]["k_10hMpc"], 0.999999)

        # Born-Infeld Proca simultaneously hits Bullet collisionlessness (sigma/m << 1) & sub-kpc range r_V ~ 0.05-5.6 pc
        for cfg in bi["born_infeld_proca_microphysics"].values():
            self.assertTrue(cfg["pass_bullet_sigma_lt_1"])
            self.assertTrue(cfg["rV_in_sub_kpc_mean_field_window"])
            self.assertLess(cfg["bullet_sigma_over_m_cm2_g"], 1e-35)

        # Schwarzschild black hole Painleve-Gullstrand regularity across r = r_s down to 0.5 r_s
        bh = d["schwarzschild_horizon_regularity"]
        self.assertTrue(bh["all_regular_across_horizon"])

    def test_08_manuscript_and_figures_exist(self) -> None:
        paper = ROOT / "paper"
        for fn in (
            "fig1_nonlinear_aqual_small_scale_and_noether.pdf",
            "fig2_aether_ppn_and_caustic_manifold.pdf",
            "fig3_born_infeld_proca_uv_and_bh_horizon.pdf",
            "Paper8_Relativistic_UV_CoArising_Gravity.pdf",
        ):
            p = paper / fn
            self.assertTrue(p.exists() and p.stat().st_size > 4000, f"Missing or empty: {p}")

    def test_09_manuscript_publication_hygiene(self) -> None:
        tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
        for forbidden in ("github.com", ".py", ".csv", ".json", ".md", "yungcrypt"):
            self.assertNotIn(forbidden, tex, f"Forbidden token {forbidden!r} in paper/main.tex")


if __name__ == "__main__":
    unittest.main()
