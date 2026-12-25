#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Original, self-contained rock-physics forward modelling code.

Forward chain (implemented from published closed-form equations, no third-party
rock-physics libraries):
    1. Hashin-Shtrikman (1963) multi-mineral solid mixture, Hill average
    2. Self-Consistent Approximation, SCA (Hill 1965; Berryman 1980a,b)
       with randomly oriented spheroidal inclusions and aspect-ratio-dependent
       geometric factors P, Q:
         - hard pores: alpha ~ 1   (vesicles / amygdales)
         - soft pores: alpha << 1  (microcracks)
    3. Brie et al. (1995) fluid mixing for water / oil / gas
    4. Gassmann (1951) fluid saturation of the dry frame
    5. Vp, Vs, K, G, E, nu, density, AI, SI, Vp/Vs

Units: elastic moduli in Pa, density in kg/m3, velocities in m/s.
Requires only numpy, scipy and matplotlib.

Usage:
    python rock_physics_forward.py --selftest
    python rock_physics_forward.py --demo
"""

import argparse
import os
import numpy as np
from scipy.optimize import root
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Multi-mineral solid mixture: Hashin-Shtrikman bounds + Hill average
# ---------------------------------------------------------------------------
def hashin_shtrikman_bounds(k, g, f):
    """
    N-phase Hashin-Shtrikman-Walpole bounds (closed form):
        K_HS = [ sum f_i / (K_i + 4 mu_ref/3) ]^(-1) - 4 mu_ref/3
        G_HS = [ sum f_i / (G_i + zeta_ref) ]^(-1) - zeta_ref
        zeta_ref = mu_ref (9 K_ref + 8 mu_ref) / [6 (K_ref + 2 mu_ref)]
    Lower bound uses the softest end-member, upper bound the stiffest.
    """
    k, g, f = map(lambda a: np.asarray(a, dtype=float), (k, g, f))
    f = f / f.sum()
    if len(k) == 1:
        return (float(k[0]), float(g[0])), (float(k[0]), float(g[0]))

    def bounds(k_ref, g_ref):
        k_b = 1.0 / np.sum(f / (k + 4.0 / 3.0 * g_ref)) - 4.0 / 3.0 * g_ref
        zeta = g_ref * (9.0 * k_ref + 8.0 * g_ref) / (6.0 * (k_ref + 2.0 * g_ref))
        g_b = 1.0 / np.sum(f / (g + zeta)) - zeta
        return float(k_b), float(g_b)

    k_lo, g_lo = bounds(k.min(), g.min())
    k_hi, g_hi = bounds(k.max(), g.max())
    return (k_lo, g_lo), (k_hi, g_hi)


def mineral_matrix(k, g, f):
    """Effective mineral matrix = Hill average of Hashin-Shtrikman bounds."""
    (kl, gl), (kh, gh) = hashin_shtrikman_bounds(k, g, f)
    return 0.5 * (kl + kh), 0.5 * (gl + gh)


# ---------------------------------------------------------------------------
# Berryman (1980b) geometric factors P and Q for spheroidal inclusions
# ---------------------------------------------------------------------------
def berryman_pq(k_i, g_i, k_m, g_m, alpha):
    """
    Geometric factors P, Q for randomly oriented spheroids of aspect ratio
    alpha <= 1 embedded in an isotropic background (k_m, g_m).

    Berryman (1980b), JASA 68(6), 1820-1831:
        P = T_iijj / 3,   Q = (T_ijij - T_iijj/3) / 5
        T_iijj = 3 F1 / F2
        T_ijij - T_iijj/3 = 2/F3 + 1/F4 + (F4 F5 + F6 F7 - F8 F9)/(F2 F4)
    For alpha = 1 the sphere limit is used directly to avoid 0/0 cancellation.
    """
    zeta = (g_m / 6.0) * (9.0 * k_m + 8.0 * g_m) / (k_m + 2.0 * g_m)
    if abs(alpha - 1.0) < 1e-7:
        return 3.0 / (3.0 * k_i + 4.0 * g_m), 1.0 / (g_i + zeta)

    nu_m = (3.0 * k_m - 2.0 * g_m) / (2.0 * (3.0 * k_m + g_m))
    a = alpha
    theta = a / (1.0 - a * a) ** 1.5 * (np.arccos(a) - a * np.sqrt(1.0 - a * a))
    f = a * a / (1.0 - a * a) * (3.0 * theta - 2.0)

    A = g_i / g_m - 1.0
    B = (k_i / k_m - g_i / g_m) / 3.0
    R = (1.0 - 2.0 * nu_m) / (2.0 * (1.0 - nu_m))

    F1 = 1.0 + A * (1.5 * (f + theta) - R * (1.5 * f + 2.5 * theta - 4.0 / 3.0))
    F2 = (1.0 + A * (1.0 + 1.5 * (f + theta) - 0.5 * R * (3.0 * f + 5.0 * theta))
          + B * (3.0 - 4.0 * R)
          + 0.5 * A * (A + 3.0 * B) * (3.0 - 4.0 * R)
          * (f + theta - R * (f - theta + 2.0 * theta**2)))
    F3 = 1.0 + A * (1.0 - (f + 1.5 * theta) + R * (f + theta))
    F4 = 1.0 + 0.25 * A * (f + 3.0 * theta - R * (f - theta))
    F5 = A * (-f + R * (f + theta - 4.0 / 3.0)) + B * theta * (3.0 - 4.0 * R)
    F6 = 1.0 + A * (1.0 + f - R * (f + theta)) + B * (1.0 - theta) * (3.0 - 4.0 * R)
    F7 = 2.0 + 0.25 * A * (3.0 * f + 9.0 * theta - R * (3.0 * f + 5.0 * theta)) \
         + B * theta * (3.0 - 4.0 * R)
    F8 = (A * (1.0 - 2.0 * R + 0.5 * f * (R - 1.0) + 0.5 * theta * (5.0 * R - 3.0))
          + B * (1.0 - theta) * (3.0 - 4.0 * R))
    F9 = A * ((R - 1.0) * f - R * theta) + B * theta * (3.0 - 4.0 * R)

    t_iijj = 3.0 * F1 / F2          # dimensionless strain-concentration trace
    t_dev = 2.0 / F3 + 1.0 / F4 + (F4 * F5 + F6 * F7 - F8 * F9) / (F2 * F4)
    # Normalise to the background stiffness so both factors carry 1/Pa
    return t_iijj / (3.0 * k_m + 4.0 * g_m), (t_dev / 5.0) / (g_m + zeta)


def sca_effective_moduli(phases):
    """
    Berryman (1980b) self-consistent approximation for N spheroidal phases.

    phases: list of (volume_fraction, K, G, aspect_ratio); fractions sum to 1.
    Void / pore phases use K = G = 0. Solves the coupled pair
        sum_p f_p (K_p - K*) P_p(K*, G*, alpha_p) = 0
        sum_p f_p (G_p - G*) Q_p(K*, G*, alpha_p) = 0
    """
    norm = [(float(p[0]), float(p[1]), float(p[2]), float(p[3]))
            for p in phases]
    tot = sum(p[0] for p in norm)
    norm = [(f / tot, k, g, a) for f, k, g, a in norm]

    solid = [(f, k, g) for f, k, g, a in norm if k > 0 and g > 0]
    fs = sum(p[0] for p in solid)
    k_m0 = sum(f * k for f, k, g in solid) / fs
    g_m0 = sum(f * g for f, k, g in solid) / fs
    phi = sum(f for f, k, g, a in norm if k == 0.0)
    k0 = max(k_m0 * (1.0 - phi) ** 2, 1e6)
    g0 = max(g_m0 * (1.0 - phi) ** 2, 1e6)

    def residual(x):
        k_m, g_m = np.exp(x)
        if k_m < 1e4 or g_m < 1e4 or k_m > 1e15 or g_m > 1e15:
            return [1e6, 1e6]
        rk, rg = 0.0, 0.0
        for f, k_i, g_i, alpha in norm:
            p, q = berryman_pq(k_i, g_i, k_m, g_m, alpha)
            rk += f * (k_i - k_m) * p
            rg += f * (g_i - g_m) * q
        # Scale to O(1) so finite-difference Jacobians are well conditioned
        scale = 3.0 * k_m + 4.0 * g_m
        return [rk * scale, rg * scale]

    sol = root(residual, np.log([k0, g0]), method="lm",
               options={"xtol": 1e-12, "ftol": 1e-12})
    if not sol.success:
        raise RuntimeError("SCA did not converge: " + sol.message)
    k_eff, g_eff = np.exp(sol.x)
    if k_eff <= 0 or g_eff <= 0:
        raise RuntimeError("SCA returned non-positive moduli")
    return float(k_eff), float(g_eff)


# ---------------------------------------------------------------------------
# Fluid mixing and Gassmann saturation
# ---------------------------------------------------------------------------
def brie_fluid_bulk(k_water, k_oil, k_gas, sw, so, e=3.0):
    """Brie et al. (1995): K_f = (Sw Kw^e + So Ko^e + Sg Kg^e)^(1/e)."""
    sg = 1.0 - sw - so
    if min(sw, so, sg) < -1e-12 or abs(sw + so + sg - 1.0) > 1e-6:
        raise ValueError("Saturations must be non-negative and sum to 1")
    return (sw * k_water**e + so * k_oil**e + sg * k_gas**e) ** (1.0 / e)


def gassmann_saturated_bulk(k_dry, k_mineral, k_fluid, phi):
    """Gassmann (1951) saturated bulk modulus; shear modulus is unchanged."""
    return float(k_dry + (1.0 - k_dry / k_mineral) ** 2 / (
        phi / k_fluid + (1.0 - phi) / k_mineral - k_dry / k_mineral**2))


def density_saturated(rho_mineral, phi, rho_fluid):
    return (1.0 - phi) * rho_mineral + phi * rho_fluid


def elastic_from_moduli(k, g, rho):
    """Return Vp, Vs, K, G, E, nu, AI, SI, Vp/Vs in SI units."""
    vp = np.sqrt((k + 4.0 / 3.0 * g) / rho)
    vs = np.sqrt(g / rho)
    return dict(vp=vp, vs=vs, k=k, g=g,
                e=9.0 * k * g / (3.0 * k + g),
                nu=(3.0 * k - 2.0 * g) / (2.0 * (3.0 * k + g)),
                ai=vp * rho, si=vs * rho, vp_vs=vp / vs, rho=rho)


# ---------------------------------------------------------------------------
# Forward model: multi-mineral + dual-porosity volcanic rock
# ---------------------------------------------------------------------------
MINERALS = {  # (K [Pa], G [Pa], rho [kg/m3]) illustrative end-members
    "quartz":         (37.0e9, 44.0e9, 2650.0),
    "feldspar":       (55.0e9, 28.0e9, 2600.0),
    "pyroxene":      (110.0e9, 65.0e9, 3250.0),
    "clay":           (25.0e9, 10.0e9, 2550.0),
    "volcanic_glass": (45.0e9, 20.0e9, 2350.0),
}
FLUIDS = {
    "water": (2.60e9, 1050.0),
    "oil":   (1.00e9, 820.0),
    "gas":   (0.02e9, 100.0),
}


def forward_model(mineral_weights, phi_hard, phi_soft,
                  alpha_hard=1.0, alpha_soft=0.01,
                  sw=1.0, so=0.0, e_brie=3.0):
    """
    Complete forward model for a dual-porosity rock.

    mineral_weights: dict mineral -> relative weight.
    phi_hard, phi_soft: volume fractions of hard and soft pores.
    alpha_hard, alpha_soft: pore aspect ratios (short/long axis).
    sw, so: water and oil saturations; gas saturation = 1 - sw - so.
    """
    phi = phi_hard + phi_soft
    if not (0.0 <= phi < 1.0):
        raise ValueError("Porosity must be in [0, 1)")

    names = list(mineral_weights.keys())
    w = np.array([mineral_weights[n] for n in names], dtype=float)
    w = w / w.sum()
    km = np.array([MINERALS[n][0] for n in names])
    gm = np.array([MINERALS[n][1] for n in names])
    rm = np.array([MINERALS[n][2] for n in names])

    k_mat, g_mat = mineral_matrix(km, gm, w)
    rho_mat = float(np.sum(w * rm))

    phases = [(1.0 - phi, k_mat, g_mat, 1.0)]
    if phi_hard > 0:
        phases.append((phi_hard, 0.0, 0.0, alpha_hard))
    if phi_soft > 0:
        phases.append((phi_soft, 0.0, 0.0, alpha_soft))
    k_dry, g_dry = sca_effective_moduli(phases)

    kw, rw = FLUIDS["water"]
    ko, ro = FLUIDS["oil"]
    kg, rg = FLUIDS["gas"]
    k_fluid = brie_fluid_bulk(kw, ko, kg, sw, so, e=e_brie)
    rho_fluid = sw * rw + so * ro + (1.0 - sw - so) * rg

    k_sat = gassmann_saturated_bulk(k_dry, k_mat, k_fluid, phi)
    rho_sat = density_saturated(rho_mat, phi, rho_fluid)

    out = elastic_from_moduli(k_sat, g_dry, rho_sat)
    out.update(k_matrix=k_mat, g_matrix=g_mat, k_dry=k_dry, g_dry=g_dry,
               k_fluid=k_fluid, phi=phi, phi_hard=phi_hard, phi_soft=phi_soft,
               sw=sw, so=so, sg=1.0 - sw - so)
    return out


# ---------------------------------------------------------------------------
# Self-tests: analytic limits and physical monotonicity
# ---------------------------------------------------------------------------
def selftest():
    checks = []

    def check(name, cond, detail=""):
        checks.append(bool(cond))
        print(("  PASS  " if cond else "  FAIL  ") + name +
              (" | " + detail if detail else ""))

    print("Self-tests:")
    (kl, gl), (kh, gh) = hashin_shtrikman_bounds([37e9, 110e9], [44e9, 65e9],
                                                 [0.6, 0.4])
    check("HS lower <= upper bulk", kl <= kh + 1e-6,
          "%.3f <= %.3f GPa" % (kl / 1e9, kh / 1e9))
    (kl1, _), (kh1, _) = hashin_shtrikman_bounds([37e9], [44e9], [1.0])
    check("HS single-mineral exact",
          abs(kl1 - 37e9) < 1e-6 and abs(kh1 - 37e9) < 1e-6)

    # Sphere SCA against Berryman (1980a) analytical scalar equation
    ks, gs = 37e9, 44e9
    k_eff, g_eff = sca_effective_moduli([(0.75, ks, gs, 1.0),
                                         (0.25, 0.0, 0.0, 1.0)])
    zeta = (g_eff / 6.0) * (9.0 * k_eff + 8.0 * g_eff) / (k_eff + 2.0 * g_eff)
    r_k = 0.75 * (ks - k_eff) * 3.0 / (3.0 * ks + 4.0 * g_eff) \
        + 0.25 * (-k_eff) * 3.0 / (4.0 * g_eff)
    r_g = 0.75 * (gs - g_eff) / (gs + zeta) + 0.25 * (-g_eff) / zeta
    check("Spherical SCA = Berryman analytic",
          abs(r_k) < 1e-9 and abs(r_g) < 1e-9,
          "residual K=%.2e, G=%.2e" % (r_k, r_g))

    # Ellipsoidal P,Q must converge to the sphere limit as alpha -> 1
    p_s, q_s = berryman_pq(0.0, 0.0, ks, gs, 1.0)
    p_e, q_e = berryman_pq(0.0, 0.0, ks, gs, 0.9999)
    check("Berryman PQ alpha -> 1 sphere limit",
          abs(p_e / p_s - 1.0) < 2e-3 and abs(q_e / q_s - 1.0) < 2e-3,
          "P %.4e vs %.4e, Q %.4e vs %.4e" % (p_e, p_s, q_e, q_s))

    k0 = gassmann_saturated_bulk(37e9, 37e9, 2.6e9, 1e-9)
    k1 = gassmann_saturated_bulk(20e9, 37e9, 1e-6, 0.25)
    check("Gassmann limits",
          abs(k0 - 37e9) < 1e3 and abs(k1 - 20e9) < 1e2,
          "K(phi->0)=%.3f GPa, K(Kf->0)=%.3f GPa" % (k0 / 1e9, k1 / 1e9))

    mw = {"quartz": 0.5, "feldspar": 0.2, "pyroxene": 0.1,
          "clay": 0.1, "volcanic_glass": 0.1}
    r0 = forward_model(mw, 0.10, 0.00)
    r1 = forward_model(mw, 0.10, 0.02)
    r2 = forward_model(mw, 0.20, 0.02)
    rg = forward_model(mw, 0.10, 0.02, sw=0.2)
    check("Soft pores reduce Vp", r1["vp"] < r0["vp"],
          "%.1f -> %.1f m/s" % (r0["vp"], r1["vp"]))
    check("Higher porosity reduces Vp", r2["vp"] < r1["vp"],
          "%.1f -> %.1f m/s" % (r1["vp"], r2["vp"]))
    check("Gas reduces Vp and AI", rg["vp"] < r1["vp"] and rg["ai"] < r1["ai"],
          "Vp %.1f -> %.1f m/s" % (r1["vp"], rg["vp"]))

    print("Result: %d/%d passed" % (sum(checks), len(checks)))
    return all(checks)


# ---------------------------------------------------------------------------
# Demo: forward modelling and sensitivity analysis
# ---------------------------------------------------------------------------
def run_demo(out_dir=None):
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    mw = {"quartz": 0.35, "feldspar": 0.25, "pyroxene": 0.10,
          "clay": 0.10, "volcanic_glass": 0.20}
    phi_hard, phi_soft = 0.12, 0.015

    print("=" * 84)
    print("Rock-physics forward model: multi-mineral + dual-porosity")
    print("Minerals:", ", ".join("%s=%.0f%%" % (k, 100 * v / sum(mw.values()))
                                 for k, v in mw.items()))
    print("Hard pores phi=%.3f (alpha=1.0), soft pores phi=%.3f (alpha=0.01)"
          % (phi_hard, phi_soft))
    print("=" * 84)

    sg_vals = np.linspace(0.0, 1.0, 21)
    rows = []
    for sg in sg_vals:
        r = forward_model(mw, phi_hard, phi_soft, sw=1.0 - sg)
        rows.append((sg, r["k_fluid"] / 1e9, r["k_dry"] / 1e9,
                     r["k"] / 1e9, r["vp"], r["vs"], r["vp_vs"], r["ai"] / 1e6))
    print("  Sg   K_fluid(GPa)  K_dry(GPa)  K_sat(GPa)   Vp(m/s)   Vs(m/s)   Vp/Vs   AI(1e6 SI)")
    for row in rows[::4]:
        print("%5.2f %12.4f %11.3f %11.3f %10.1f %9.1f %8.4f %9.3f" % row)
    with open(os.path.join(out_dir, "gas_saturation_sweep.csv"), "w",
              encoding="utf-8") as f:
        f.write("Sg,K_fluid_GPa,K_dry_GPa,K_sat_GPa,Vp_m_s,Vs_m_s,Vp_Vs,AI_1e6_SI\n")
        for row in rows:
            f.write(",".join("%.6f" % v for v in row) + "\n")

    phi_tot = 0.135
    sens = []
    # Beyond ~20% soft-pore share at alpha=0.01, SCA predicts frame collapse
    for sf in np.linspace(0.0, 0.20, 11):
        r = forward_model(mw, phi_tot * (1.0 - sf), phi_tot * sf, sw=0.7)
        sens.append((sf, r["vp"], r["vs"], r["vp_vs"]))

    plt.rcParams.update({"font.size": 9, "axes.linewidth": 1.0,
                         "xtick.direction": "in", "ytick.direction": "in"})
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([r[0] for r in rows], [r[4] for r in rows],
            color="#1f77b4", lw=2, ls="-", marker="o", ms=3, label="Vp")
    ax.plot([r[0] for r in rows], [r[5] for r in rows],
            color="#d62728", lw=2, ls="--", marker="s", ms=3, label="Vs")
    ax.set_xlabel("Gas saturation Sg (Sw = 1 - Sg)")
    ax.set_ylabel("Velocity (m/s)")
    ax.set_title("Gassmann + Brie: velocity vs gas saturation")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "gas_saturation_velocity.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([100 * s[0] for s in sens], [s[1] for s in sens],
            color="#1f77b4", lw=2, ls="-", marker="o", ms=3, label="Vp")
    ax.plot([100 * s[0] for s in sens], [s[2] for s in sens],
            color="#d62728", lw=2, ls="--", marker="s", ms=3, label="Vs")
    ax.set_xlabel("Soft-pore fraction of total porosity (%)")
    ax.set_ylabel("Velocity (m/s)")
    ax.set_title("SCA dual porosity: microcrack sensitivity at phi = 0.135")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "soft_pore_sensitivity.png"), dpi=160)
    plt.close(fig)

    print("Saved: gas_saturation_sweep.csv, gas_saturation_velocity.png,"
          " soft_pore_sensitivity.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Original rock-physics forward model")
    parser.add_argument("--selftest", action="store_true", help="run analytic checks")
    parser.add_argument("--demo", action="store_true", help="run forward demo")
    parser.add_argument("--out-dir", default=None, help="output directory")
    args = parser.parse_args()
    if not (args.selftest or args.demo):
        args.selftest = args.demo = True
    ok = True
    if args.selftest:
        ok = selftest()
    if args.demo:
        run_demo(args.out_dir)
    if not ok:
        raise SystemExit(1)
