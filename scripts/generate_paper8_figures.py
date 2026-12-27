#!/usr/bin/env python3
"""Pure-Python PDF 1.4 vector figure generator for Paper VIII:
Relativistic and UV Completion of the Co-Arising Gravitational Vacuum.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class PDFCanvas:
    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.ops: list[str] = []

    def color_stroke(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def color_fill(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def linewidth(self, lw: float) -> None:
        self.ops.append(f"{lw:.2f} w")

    def dash(self, pattern: str = "") -> None:
        self.ops.append(f"[{pattern}] 0 d")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 2:
            return
        cmd = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            cmd.append(f"{x:.2f} {y:.2f} l")
        cmd.append("S")
        self.ops.append(" ".join(cmd))

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.55228475 * r
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {op}"
        )

    def text(self, x: float, y: float, s: str, size: float = 8.0, bold: bool = False, align: str = "left", angle_deg: float = 0.0) -> None:
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * (0.53 if bold else 0.49)
        if align == "center" and angle_deg == 0.0:
            x -= 0.5 * est_w
        elif align == "right" and angle_deg == 0.0:
            x -= est_w
        if angle_deg == 0.0:
            self.ops.append(f"BT {font} {size:.1f} Tf {x:.2f} {y:.2f} Td ({esc(s)}) Tj ET")
        else:
            rad = math.radians(angle_deg)
            c, sn = math.cos(rad), math.sin(rad)
            self.ops.append(f"BT {font} {size:.1f} Tf {c:.4f} {sn:.4f} {-sn:.4f} {c:.4f} {x:.2f} {y:.2f} Tm ({esc(s)}) Tj ET")

    def save(self, path: Path) -> None:
        stream = ("\n".join(self.ops) + "\n").encode("latin1")
        objs: list[bytes] = []
        objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
        objs.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
        objs.append(
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n".encode("latin1")
        )
        objs.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
        objs.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n")
        objs.append(
            f"6 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin1") + stream + b"endstream\nendobj\n"
        )
        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for obj in objs:
            offsets.append(len(out))
            out.extend(obj)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin1"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin1"))
        out.extend(
            f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin1")
        )
        path.write_bytes(bytes(out))


def draw_panel_box(c: PDFCanvas, x0: float, y0: float, pw: float, ph: float, title: str, xlabel: str, ylabel: str) -> None:
    c.color_stroke(0.15, 0.15, 0.15)
    c.linewidth(0.8)
    c.dash("")
    c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.color_fill(0.08, 0.08, 0.08)
    c.text(x0 + 0.5 * pw, y0 + ph + 7.0, title, size=8.5, bold=True, align="center")
    c.text(x0 + 0.5 * pw, y0 - 24.0, xlabel, size=8.0, align="center")
    c.text(x0 - 30.0, y0 + 0.5 * ph - 20.0, ylabel, size=8.0, angle_deg=90.0)


def make_fig1() -> None:
    d3 = json.loads((RESULTS / "03_check1_nonlinear_2d_helmholtz_aqual_pde.json").read_text())
    c = PDFCanvas(540.0, 225.0)
    pw, ph = 205.0, 148.0

    # Panel (a): Wide-binary boost 2-100 kAU (log-log)
    x0, y0 = 48.0, 42.0
    draw_panel_box(c, x0, y0, pw, ph, "(a) Nonlinear 2D Wide-Binary Boost", "Binary Separation s (kAU)", "Boost gamma-1 (%)")
    lxmin, lxmax = math.log10(1.5), math.log10(140.0)
    lymin, lymax = -6.0, 1.6
    mx = lambda v: x0 + pw * (math.log10(v) - lxmin) / (lxmax - lxmin)
    my = lambda v: y0 + ph * (math.log10(v) - lymin) / (lymax - lymin)

    # Shaded Gaia window 5-20 kAU
    c.color_fill(0.88, 0.94, 0.98)
    c.rect(mx(5.0), y0 + 0.5, mx(20.0) - mx(5.0), ph - 1.0, fill=True, stroke=False)

    # Ticks & grid
    c.color_stroke(0.82, 0.82, 0.82)
    c.linewidth(0.4)
    c.dash("2 2")
    for xv in (2, 5, 10, 20, 50, 100):
        px = mx(xv)
        c.line(px, y0, px, y0 + ph)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(px, y0 - 11.0, str(xv), size=7.0, align="center")
    for ly in (-6, -4, -2, 0, 1):
        py = my(10.0**ly)
        c.line(x0, py, x0 + pw, py)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(x0 - 4.0, py - 2.5, f"1e{ly}", size=6.8, align="right")

    # Thresholds
    c.color_stroke(0.75, 0.22, 0.17)
    c.linewidth(1.0)
    c.dash("4 2")
    c.line(x0, my(2.0), x0 + pw, my(2.0))
    c.color_fill(0.75, 0.22, 0.17)
    c.text(x0 + 4.0, my(2.0) + 3.0, "Strict Gaia bound (+2%)", size=6.6)

    c.color_stroke(0.45, 0.45, 0.45)
    c.dash("2 2")
    c.line(x0, my(16.1), x0 + pw, my(16.1))
    c.color_fill(0.35, 0.35, 0.35)
    c.text(x0 + 4.0, my(16.1) + 2.5, "Unscreened (+16.1%)", size=6.5)

    wb = d3["solar_system_and_wide_binaries_2d_nonlinear"]["wide_binary_scan"]
    pts = [(mx(s), my(wb[f"{s}kAU"]["vel_boost_pct"])) for s in (2, 5, 10, 20, 50, 100)]
    c.color_stroke(0.11, 0.31, 0.45)
    c.linewidth(1.8)
    c.dash("")
    c.polyline(pts)
    c.color_fill(0.11, 0.31, 0.45)
    for px, py in pts:
        c.circle(px, py, 2.5, fill=True, stroke=False)
    c.text(x0 + 5.0, y0 + 10.0, "4D Helmholtz-AQUAL (lam_D=0.45 pc)", size=6.6, bold=True)

    # Panel (b): 3D Nonlinear Noether momentum convergence
    x1 = 315.0
    draw_panel_box(c, x1, y0, pw, ph, "(b) 3D Nonlinear Noether Momentum", "3D Grid N (N^3 box)", "|F_net| / F_ph")
    nmin, nmax = 28.0, 68.0
    lymin2, lymax2 = -11.5, 2.0
    mx2 = lambda n: x1 + pw * (n - nmin) / (nmax - nmin)
    my2 = lambda v: y0 + ph * (math.log10(v) - lymin2) / (lymax2 - lymin2)

    c.color_stroke(0.82, 0.82, 0.82)
    c.linewidth(0.4)
    c.dash("2 2")
    for nv in (32, 48, 64):
        px = mx2(nv)
        c.line(px, y0, px, y0 + ph)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(px, y0 - 11.0, str(nv), size=7.0, align="center")
    for ly in (-10, -8, -6, -4, -2, 0, 2):
        py = my2(10.0**ly)
        c.line(x1, py, x1 + pw, py)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(x1 - 4.0, py - 2.5, f"1e{ly}", size=6.8, align="right")

    c.color_stroke(0.75, 0.22, 0.17)
    c.linewidth(1.0)
    c.dash("4 2")
    c.line(x1, my2(20.0), x1 + pw, my2(20.0))
    c.color_fill(0.75, 0.22, 0.17)
    c.text(x1 + 4.0, my2(20.0) - 9.0, "Pointwise non-conservative (20 F_ph)", size=6.5)

    for key, col, lbl, ly_off in (
        ("s_eq_lamD_93kAU", (0.07, 0.48, 0.40), "s = lam_D (93 kAU): 4.4e-11", 0.0),
        ("s_eq_2lamD_186kAU", (0.83, 0.33, 0.00), "s = 2 lam_D (186 kAU): 1.3e-10", 11.0),
    ):
        lvls = d3["active_mond_3d_nonlinear_noether"][key]["levels"]
        pts2 = [(mx2(r["N"]), my2(r["abs_Fnet_over_Fph"])) for r in lvls]
        c.color_stroke(*col)
        c.linewidth(1.8)
        c.dash("" if ly_off == 0.0 else "4 2")
        c.polyline(pts2)
        c.color_fill(*col)
        for px, py in pts2:
            c.circle(px, py, 2.5, fill=True, stroke=False)
        c.text(x1 + 6.0, y0 + 18.0 + ly_off, lbl, size=6.6, bold=True)

    c.save(PAPER / "fig1_nonlinear_aqual_small_scale_and_noether.pdf")


def make_fig2() -> None:
    c = PDFCanvas(540.0, 225.0)
    pw, ph = 205.0, 148.0
    x0, y0 = 48.0, 42.0

    # Panel (a): Einstein-Aether (c2, c14) plane
    draw_panel_box(c, x0, y0, pw, ph, "(a) Einstein-Aether PPN & Caustic Plane", "log10(c_2)", "log10(c_14)")
    xmin, xmax = -7.0, -0.8
    ymin, ymax = -11.0, -0.3
    mx = lambda lx: x0 + pw * (lx - xmin) / (xmax - xmin)
    my = lambda ly: y0 + ph * (ly - ymin) / (ymax - ymin)

    # Shaded caustic-free open PPN band: c2 in [0.023, 0.15], c14 in [1e-11, 4e-9]
    c.color_fill(0.84, 0.95, 0.87)
    c.rect(mx(math.log10(0.023)), y0 + 0.5, mx(math.log10(0.15)) - mx(math.log10(0.023)), my(math.log10(4e-9)) - y0, fill=True, stroke=False)

    c.color_stroke(0.82, 0.82, 0.82)
    c.linewidth(0.4)
    c.dash("2 2")
    for lx in (-6, -4, -2, -1):
        px = mx(lx)
        c.line(px, y0, px, y0 + ph)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(px, y0 - 11.0, f"1e{lx}", size=7.0, align="center")
    for ly in (-10, -8, -6, -4, -2):
        py = my(ly)
        c.line(x0, py, x0 + pw, py)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(x0 - 4.0, py - 2.5, f"1e{ly}", size=6.8, align="right")

    # Exact alpha_2 = 0, c_S = c line
    c2_arr = np.logspace(-7, -0.8, 120)
    c14_arr = c2_arr / (1.0 + 2.0 * c2_arr)
    pts = [(mx(math.log10(a)), my(math.log10(b))) for a, b in zip(c2_arr, c14_arr) if ymin <= math.log10(b) <= ymax]
    c.color_stroke(0.11, 0.31, 0.45)
    c.linewidth(1.8)
    c.dash("")
    c.polyline(pts)

    # Caustic floor c2 = 0.023
    c.color_stroke(0.75, 0.22, 0.17)
    c.linewidth(1.1)
    c.dash("4 2")
    c.line(mx(math.log10(0.023)), y0, mx(math.log10(0.023)), y0 + ph)

    # Benchmark point (c2=0.05, c14=5e-10) & failed pure Maxwell (1e-6, 0.10)
    c.color_fill(0.08, 0.45, 0.22)
    c.circle(mx(math.log10(0.05)), my(math.log10(5e-10)), 3.5, fill=True, stroke=False)
    c.color_fill(0.75, 0.22, 0.17)
    c.circle(mx(-6.0), my(-1.0), 3.2, fill=True, stroke=False)
    c.text(mx(-6.0) + 5.0, my(-1.0) - 2.0, "Pure Maxwell (alpha_1=-0.40)", size=6.3)
    c.color_fill(0.11, 0.31, 0.45)
    c.text(x0 + 5.0, y0 + 95.0, "Exact alpha_2=0, c_S=c", size=6.5, bold=True)
    c.color_fill(0.08, 0.45, 0.22)
    c.text(x0 + 5.0, y0 + 12.0, "Open Band (c_2=0.05, c_14=5e-10)", size=6.4, bold=True)

    # Panel (b): Scalar dispersion v_g(k)/c
    x1 = 315.0
    draw_panel_box(c, x1, y0, pw, ph, "(b) Aether-Projected Dispersion", "log10(k * lam_D)", "Group Vel. v_g / c")
    lx2min, lx2max = -3.0, 3.0
    y2min, y2max = -0.18, 1.15
    mx2 = lambda lx: x1 + pw * (lx - lx2min) / (lx2max - lx2min)
    my2 = lambda v: y0 + ph * (v - y2min) / (y2max - y2min)

    c.color_stroke(0.82, 0.82, 0.82)
    c.linewidth(0.4)
    c.dash("2 2")
    for lx in (-3, -2, -1, 0, 1, 2, 3):
        px = mx2(lx)
        c.line(px, y0, px, y0 + ph)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(px, y0 - 11.0, str(lx), size=7.0, align="center")
    for yv in (0.0, 0.5, 1.0):
        py = my2(yv)
        c.line(x1, py, x1 + pw, py)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(x1 - 4.0, py - 2.5, f"{yv:.1f}", size=7.0, align="right")

    c.color_stroke(0.75, 0.22, 0.17)
    c.linewidth(1.0)
    c.dash("3 2")
    c.line(x1, my2(1.0), x1 + pw, my2(1.0))

    kappas = np.logspace(-3, 3, 240)
    for chi_M, col, dash_pat, lbl, ly_txt in (
        (1.0, (0.11, 0.31, 0.45), "", "chi_M = 1", 0.52),
        (10.0, (0.07, 0.48, 0.40), "4 2", "chi_M = 10", 0.32),
        (100.0, (0.83, 0.33, 0.00), "2 2", "chi_M = 100 (roton dip)", 0.12),
    ):
        om = kappas * np.sqrt((1.0 + chi_M / ((1.0 + kappas**2) ** 2)) / (1.0 + chi_M))
        vg = np.gradient(om, kappas)
        pts2 = [(mx2(math.log10(k)), my2(float(v))) for k, v in zip(kappas, vg)]
        c.color_stroke(*col)
        c.linewidth(1.6)
        c.dash(dash_pat)
        c.polyline(pts2)
        c.color_fill(*col)
        c.text(x1 + 98.0, my2(ly_txt), lbl, size=6.6, bold=True)

    c.save(PAPER / "fig2_aether_ppn_and_caustic_manifold.pdf")


def make_fig3() -> None:
    d5 = json.loads((RESULTS / "05_check3_uv_proca_pngb_and_bh_horizon.json").read_text())
    c = PDFCanvas(540.0, 225.0)
    pw, ph = 205.0, 148.0
    x0, y0 = 48.0, 42.0

    # Panel (a): Lyman-alpha T^2(k, z=4.2)
    draw_panel_box(c, x0, y0, pw, ph, "(a) Lyman-alpha Transfer (z=4.2)", "Wavenumber k (h/Mpc)", "T^2(k, z=4.2)")
    kmin, kmax = 0.0, 11.0
    tmin, tmax = -0.05, 1.12
    mx = lambda k: x0 + pw * (k - kmin) / (kmax - kmin)
    my = lambda t: y0 + ph * (t - tmin) / (tmax - tmin)

    c.color_stroke(0.82, 0.82, 0.82)
    c.linewidth(0.4)
    c.dash("2 2")
    for kv in (1, 5, 10):
        px = mx(kv)
        c.line(px, y0, px, y0 + ph)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(px, y0 - 11.0, str(kv), size=7.0, align="center")
    for tv in (0.0, 0.5, 1.0):
        py = my(tv)
        c.line(x0, py, x0 + pw, py)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(x0 - 4.0, py - 2.5, f"{tv:.1f}", size=7.0, align="right")

    lya = d5["born_infeld_proca_uv_and_lya"]["lyman_alpha_T2_z4p2"]
    for key, col, dash_pat, lbl, yt in (
        ("p6_aether_covariant", (0.07, 0.48, 0.40), "", "Covariant p=3,6 (T^2=1.000)", 1.03),
        ("p1_aether_covariant", (0.83, 0.33, 0.00), "4 2", "Covariant p=1 (BI Proca)", 0.62),
        ("p6_absolute_rho_max", (0.75, 0.22, 0.17), "2 2", "Fixed rho_max (z=14.6 spike)", 0.16),
    ):
        vals = [min(lya[key][f"k_{k}hMpc"], 1.08) for k in (1, 5, 10)]
        pts = [(mx(k), my(v)) for k, v in zip((1, 5, 10), vals)]
        c.color_stroke(*col)
        c.linewidth(1.7)
        c.dash(dash_pat)
        c.polyline(pts)
        c.color_fill(*col)
        for px, py in pts:
            c.circle(px, py, 2.5, fill=True, stroke=False)
        c.text(x0 + 8.0, my(yt), lbl, size=6.5, bold=True)

    # Panel (b): 10 M_sun Schwarzschild Black Hole PG Horizon Trace
    x1 = 315.0
    draw_panel_box(c, x1, y0, pw, ph, "(b) 10 M_sun BH Horizon Trace", "log10(r / r_s)  [0 = Horizon]", "log10(Field Ratio)")
    rmin, rmax = -0.35, 2.1
    lymin2, lymax2 = -35.0, -1.0
    mx2 = lambda lr: x1 + pw * (lr - rmin) / (rmax - rmin)
    my2 = lambda lf: y0 + ph * (lf - lymin2) / (lymax2 - lymin2)

    c.color_stroke(0.82, 0.82, 0.82)
    c.linewidth(0.4)
    c.dash("2 2")
    for lr in (0, 1, 2):
        px = mx2(lr)
        c.line(px, y0, px, y0 + ph)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(px, y0 - 11.0, f"10^{lr}" if lr > 0 else "r_s", size=7.0, align="center")
    for lf in (-30, -20, -10, -5):
        py = my2(lf)
        c.line(x1, py, x1 + pw, py)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(x1 - 4.0, py - 2.5, f"1e{lf}", size=6.6, align="right")

    # Horizon line r = r_s
    c.color_stroke(0.75, 0.22, 0.17)
    c.linewidth(1.1)
    c.dash("4 2")
    c.line(mx2(0.0), y0, mx2(0.0), y0 + ph)
    c.color_fill(0.75, 0.22, 0.17)
    c.text(mx2(0.0) + 3.0, y0 + ph - 12.0, "Horizon r=r_s", size=6.5, bold=True)

    bh = d5["schwarzschild_horizon_regularity"]["horizon_trace"]
    pts_w = [(mx2(math.log10(r["r_over_rs"])), my2(math.log10(r["max_water_force_over_gN"]))) for r in bh]
    pts_p = [(mx2(math.log10(r["r_over_rs"])), my2(math.log10(r["max_proca_barrier_over_x"]))) for r in bh]

    c.color_stroke(0.11, 0.31, 0.45)
    c.linewidth(1.8)
    c.dash("")
    c.polyline(pts_w)
    c.color_fill(0.11, 0.31, 0.45)
    for px, py in pts_w:
        c.circle(px, py, 2.4, fill=True, stroke=False)
    c.text(x1 + 52.0, my2(-29.0), "Water |g_phi|/g_N (<=1e-32)", size=6.4, bold=True)

    c.color_stroke(0.83, 0.33, 0.00)
    c.linewidth(1.8)
    c.dash("4 2")
    c.polyline(pts_p)
    c.color_fill(0.83, 0.33, 0.00)
    for px, py in pts_p:
        c.circle(px, py, 2.4, fill=True, stroke=False)
    c.text(x1 + 52.0, my2(-8.0), "Proca Phi_rep/x (<=1e-5)", size=6.4, bold=True)

    c.save(PAPER / "fig3_born_infeld_proca_uv_and_bh_horizon.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 pure-Python vector PDF figures for Paper VIII.")
