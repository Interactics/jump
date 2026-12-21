"""Stage 1 with the landing inside the TO, plus a limit on the mean leg swing rate in flight.

Copy of stage1_srmp_landing_b.py with one more constraint (omega_max, off by default) and td = "height" as default:

    |th_td - th_lo| <= omega_max * t_f        th = angle of the foot-CoM line, lo = lift-off, td = touch-down

The SRMP leg is massless, so without this the leg angle jumps from th_lo to th_td for free. This bounds only the MEAN
rate of the foot-CoM line; it adds no swing dynamics (no reaction on L or the trunk), and it is not the hip joint rate.

stage1_srmp_landing_b.py is a copy of stage1_srmp.py (joint mode, flat ground), changed as follows. Nothing here is in the paper.

  | item         | paper                          | here                                                    |
  | Eq. 27       | th_end + th_init = 0           | removed                                                 |
  | Eq. 26 state | th_l (foot-CoM line)           | alpha (barbell absolute angle), d alpha / dt = L / rho  |
  | Eq. 17       | 2 px + vx t_f = l              | px_to + vx t_f - phi_td sin(th_td) = l                  |
  | flight time  | t_f = 2 vz / g                 | CoM falls to the landing height phi_td cos(th_td)       |
  | new unknowns | -                              | th_td, phi_td (leg angle / length at touch-down)        |
  | new blocks   | -                              | touch-down link, landing phase (to rest in the crouch)  |

Landing phase = the launch model again, support point moved to the landing foot (x = l).
The massless leg has no impact: position, velocity and acceleration are continuous at touch-down.
Landing cost: the paper has none. The launch running cost is reused with the Table I weights (no new weights);
only friction (MU) is a new number.

    python -m humanoid_jump.stages.stage1_srmp_landing_swing [h l [omega_max]]     # default 0.10 m, 0.40 m, no limit
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import casadi as ca
import numpy as np

from humanoid_jump.collocation import trapezoid
from humanoid_jump.models.srmp import COP_RANGE, G, MASS, PHI_RANGE, RHO_RANGE, q_of

ROOT = Path(__file__).resolve().parents[2]
N_L, N_F, N_D = 40, 30, 40

# Table I (launch) and Table II (flight)
W_U = np.array([1e4, 1e2, 1e3, 1e4])
W_TH, W_V, W_L, W_LD, W_PL = 1e5, np.array([1e3, 1e6]), 5e2, 1e3, 1e8
W_T = 5e7                     # Table I says 5e5; with that t_sl is not determined (3.4 s unbounded). 5e7 -> 0.84 s
W_UF, W_IF = 1.0, 0.1

# Crouch a = 0.8 rad, arms down (scripts/srmp_numbers.py): CoM (0.048, 0.725) m, rho 7.08 kg m^2
P0, RHO0 = (0.048, 0.725), 7.08
TH_POS = (-0.3, 0.3)          # Eq. 20 bound on the barbell's absolute angle at take-off [rad]
L_MAX = 40.0                  # Eq. 23 bound on |L| [kg m^2/s]
MU = 0.7                      # friction in the landing phase (new)
TH_TD = (-0.6, 0.0)           # touch-down leg angle [rad]: the foot lands ahead of the CoM
T_D = (0.2, 3.0)              # landing duration [s]
OMEGA_HIP = 23.0              # hip pitch velocity limit [rad/s], third_party/.../h1_2_handless.urdf (left/right_hip_pitch_joint)
OMEGA_LEG = 1.74              # mean swing rate that keeps hip / knee / ankle pitch within their URDF velocity limits [rad/s]:
                              # half of 3.48, the lowest peak rate with the foot level (ankle pitch 9 rad/s); scripts/swing_rate_limit.py
SCALE = 1e-4                  # objective scaling for IPOPT (weights go up to 1e8)
KEYS = ("p", "v", "a", "rho", "drho", "ddrho", "L", "Ld", "F")


def _ipopt(o, max_iter=3000):
    o.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": max_iter})
    t0 = time.perf_counter()
    try:
        val, ok = o.solve().value, True
    except RuntimeError:
        val, ok = o.debug.value, False
    return val, ok, o.stats()["iter_count"], (time.perf_counter() - t0) * 1e3


def _contact(o, q, friction):
    """Unilateral contact + CoP (Eq. 22 times Fz) for one node; optional friction cone."""
    p, a = q["p"], q["a"]
    fx, fz = MASS * a[0], MASS * (a[1] + G)
    mom = MASS * p[0] * (a[1] + G) - MASS * p[1] * a[0] - q["Ld"]     # = X_CoP * Fz   (Eq. 21)
    o.subject_to(fz >= 0)
    o.subject_to(COP_RANGE[0] * fz <= mom)
    o.subject_to(mom <= COP_RANGE[1] * fz)
    if friction:
        o.subject_to(o.bounded(-MU * fz, fx, MU * fz))


def _running(X, U, Q, N):
    """Eqs. 11, 12, 14, 15 (sums, as in the paper)."""
    return sum(ca.dot(W_U, U[:, k] ** 2) + ca.dot(W_V, Q[k]["v"] ** 2) + W_LD * Q[k]["Ld"] ** 2 + W_PL * X[2, k] ** 2
               for k in range(N + 1))


def _phase_out(val, X, Q, N):
    out = {n: np.array([np.ravel(val(Q[k][n])) for k in range(N + 1)]).squeeze() for n in KEYS}
    fz = MASS * (out["a"][:, 1] + G)
    mom = MASS * out["p"][:, 0] * (out["a"][:, 1] + G) - MASS * out["p"][:, 1] * out["a"][:, 0] - out["Ld"]
    cop = np.where(fz > 1.0, mom / np.maximum(fz, 1.0), np.nan)       # undefined while the foot is unloaded
    return dict(X=val(X), fz=fz, fx=MASS * out["a"][:, 0], cop=cop, **out)


def solve(h_jump: float, l_jump: float, t_max: float = 2.0, td: str = "height",
          omega_max: float | None = None) -> dict:
    """td = touch-down posture: "free" (th_td, phi_td both free), "height" (CoM lands at the take-off height, so
    t_f = 2 vz / g as in the paper; the leg angle stays free) or "mirror" (the paper: mirrored take-off, a baseline).
    omega_max = limit on the mean swing rate of the foot-CoM line in flight [rad/s]; None = no limit."""
    vz_exp = np.sqrt(2 * G * h_jump)
    o = ca.Opti()

    # ---------------------------------------------------------------- launch (Eqs. 9-23, unchanged)
    X, U, T = o.variable(12, N_L + 1), o.variable(4, N_L + 1), o.variable()
    trapezoid(o, lambda x, u: ca.vertcat(x[4:12], u), X, U, T / N_L)
    Q = [q_of(X[:, k]) for k in range(N_L + 1)]

    th0, phi0, r0 = np.arctan2(P0[0], P0[1]), np.hypot(*P0), np.sqrt(RHO0 / MASS)
    x0 = np.r_[th0, phi0, 0.0, r0, np.zeros(8)]
    o.subject_to(X[:, 0] == x0)                       # at rest: CoP = CoM x (Sec. IV-A5)
    o.subject_to(o.bounded(0.15, T, t_max))
    o.subject_to(o.bounded(PHI_RANGE[0], X[1, :], PHI_RANGE[1]))
    for k in range(N_L + 1):
        _contact(o, Q[k], friction=False)
        o.subject_to(o.bounded(RHO_RANGE[0], Q[k]["rho"], RHO_RANGE[1]))   # Eq. 23 (and 19 at k = N)
        o.subject_to(o.bounded(-L_MAX, Q[k]["L"], L_MAX))

    e = Q[N_L]
    o.subject_to(e["v"][1] == vz_exp)                                  # Eq. 18
    o.subject_to(e["a"] == ca.vertcat(0, -G))                          # Eq. 18: GRF = 0
    o.subject_to(e["Ld"] == 0)                                         # Eq. 19
    alpha_to = X[0, N_L] + X[2, N_L]
    o.subject_to(o.bounded(TH_POS[0], alpha_to, TH_POS[1]))            # Eq. 20
    J = W_TH * alpha_to**2 + W_L * e["L"] ** 2 + W_T * T**2 + _running(X, U, Q, N_L)   # Eqs. 11-16

    # ---------------------------------------------------------------- touch-down posture (new unknowns)
    th_td, phi_td = o.variable(), o.variable()
    if td == "mirror":
        o.subject_to(th_td == -X[0, N_L]); o.subject_to(phi_td == X[1, N_L])
    else:
        o.subject_to(o.bounded(TH_TD[0], th_td, TH_TD[1]))
        o.subject_to(o.bounded(PHI_RANGE[0], phi_td, PHI_RANGE[1]))
    d_land = -phi_td * ca.sin(th_td)                                   # foot ahead of the CoM at touch-down
    z_td = phi_td * ca.cos(th_td)                                      # CoM height at touch-down
    if td == "height":
        o.subject_to(z_td == e["p"][1])
    t_f = (vz_exp + ca.sqrt(vz_exp**2 + 2 * G * (e["p"][1] - z_td))) / G   # falling root; = 2 vz / g at equal height
    o.subject_to(e["p"][0] + e["v"][0] * t_f + d_land == l_jump)       # replaces Eq. 17
    swing = th_td - X[0, N_L]                                          # touch-down minus lift-off leg angle
    if omega_max is not None:
        o.subject_to(o.bounded(-omega_max * t_f, swing, omega_max * t_f))

    # ---------------------------------------------------------------- flight (Eqs. 24-26, 28; Eq. 27 removed)
    XF, UF = o.variable(4, N_F + 1), o.variable(1, N_F + 1)            # (alpha, rho, drho, ddrho)
    trapezoid(o, lambda x, u: ca.vertcat(e["L"] / x[1], x[2], x[3], u), XF, UF, t_f / N_F)
    o.subject_to(XF[:, 0] == ca.vertcat(alpha_to, e["rho"], e["drho"], e["ddrho"]))     # Eq. 28
    o.subject_to(o.bounded(RHO_RANGE[0], XF[1, :], RHO_RANGE[1]))
    J += W_IF * ca.sumsqr(XF[3, :]) + W_UF * ca.sumsqr(UF)             # Eq. 25

    # ---------------------------------------------------------------- landing (support point = landing foot)
    XD, UD, TD = o.variable(12, N_D + 1), o.variable(4, N_D + 1), o.variable()
    trapezoid(o, lambda x, u: ca.vertcat(x[4:12], u), XD, UD, TD / N_D)
    QD = [q_of(XD[:, k]) for k in range(N_D + 1)]
    o.subject_to(o.bounded(T_D[0], TD, T_D[1]))
    o.subject_to(o.bounded(PHI_RANGE[0], XD[1, :], PHI_RANGE[1]))

    s = QD[0]                                                          # touch-down link: 12 rows for 12 states
    o.subject_to(XD[0, 0] == th_td)
    o.subject_to(XD[1, 0] == phi_td)
    o.subject_to(XD[0, 0] + XD[2, 0] == XF[0, N_F])                    # barbell absolute angle
    o.subject_to(s["rho"] == XF[1, N_F])
    o.subject_to(s["v"] == ca.vertcat(e["v"][0], vz_exp - G * t_f))    # ballistic CoM velocity, no impact
    o.subject_to(s["L"] == e["L"])                                     # L is conserved in flight
    o.subject_to(s["drho"] == XF[2, N_F])
    o.subject_to(s["a"] == ca.vertcat(0, -G))                          # the force starts from zero
    o.subject_to(s["Ld"] == 0)
    o.subject_to(s["ddrho"] == XF[3, N_F])

    for k in range(N_D + 1):
        if k > 0:                                                      # k = 0 has GRF = 0 by the link: rows would be 0 >= 0
            _contact(o, QD[k], friction=True)
        o.subject_to(o.bounded(RHO_RANGE[0], QD[k]["rho"], RHO_RANGE[1]))
        o.subject_to(o.bounded(-L_MAX, QD[k]["L"], L_MAX))
    o.subject_to(XD[:, N_D] == x0)                                     # at rest in the initial crouch, on the new foot
    J += W_T * TD**2 + _running(XD, UD, QD, N_D)
    o.minimize(SCALE * J)

    # ---------------------------------------------------------------- initial guess
    o.set_initial(X, np.tile(x0[:, None], N_L + 1))
    o.set_initial(X[1, :], np.linspace(phi0, 0.9, N_L + 1))
    o.set_initial(T, 0.5)
    o.set_initial(XF[1, :], RHO0)
    g_td = (-0.11, 0.85)
    o.set_initial(th_td, g_td[0]); o.set_initial(phi_td, g_td[1])
    xd0 = np.r_[g_td[0], g_td[1], 0.0, r0, np.zeros(8)]
    o.set_initial(XD, xd0[:, None] + (x0 - xd0)[:, None] * np.linspace(0, 1, N_D + 1)[None, :])
    o.set_initial(TD, 0.6)
    val, ok, iters, ms = _ipopt(o)

    Ts, tf, TDs = val(T), float(val(t_f)), val(TD)
    la, ld = _phase_out(val, X, Q, N_L), _phase_out(val, XD, QD, N_D)
    XFs, L = val(XF), la["L"][-1]
    fl = dict(ok=ok, iters=iters, ms=ms, t=np.linspace(0, tf, N_F + 1), X=XFs, L=L, omega=L / XFs[1],
              alpha0=XFs[0, 0], alpha_end=XFs[0, -1])                  # X[0] is alpha here, not the leg-line angle
    ld.update(t=np.linspace(0, TDs, N_D + 1), T=TDs, U=val(UD))
    # same keys as stage1_srmp.launch(), so Stage 2 / 3 can read this as ``ref``
    return dict(ok=ok, iters=iters, ms=ms, t=np.linspace(0, Ts, N_L + 1), T=Ts, U=val(U), t_f=tf, vz_exp=vz_exp,
                h_jump=h_jump, l_jump=l_jump, land_offset=float(val(d_land)), box=None, flight=fl, landing=ld,
                td=td, th_td=float(val(th_td)), phi_td=float(val(phi_td)), cost=float(val(o.f)),
                omega_max=omega_max, th_lo=float(val(X[0, N_L])), swing=float(val(swing)),
                swing_rate=abs(float(val(swing))) / tf, **la)


def active(r: dict) -> bool:
    return r["omega_max"] is not None and abs(r["swing_rate"] - r["omega_max"]) < 1e-4


def report(r: dict) -> None:
    la, fl, ld, e = r, r["flight"], r["landing"], -1
    on, cp = ld["fz"] > 50, ld["v"][0, 0] * np.sqrt(ld["p"][0, 1] / G)
    print(f"[stage1 + landing, td = {r['td']}] ok={r['ok']} iters {r['iters']} {r['ms']:.0f} ms | t_sl {r['T']:.3f} s, t_f {r['t_f']:.3f} s "
          f"(2 vz / g = {2 * r['vz_exp'] / G:.3f}), t_land {ld['T']:.3f} s | cost {r['cost']:.4f}")
    print(f"  take-off: CoM ({la['p'][e, 0]:.3f}, {la['p'][e, 1]:.3f}) m, v ({la['v'][e, 0]:.3f}, {la['v'][e, 1]:.3f}) m/s | "
          f"leg {np.degrees(la['X'][0, e]):.2f} deg, {la['X'][1, e]:.3f} m | L {la['L'][e]:.2f} kg m^2/s | rho {la['rho'][e]:.2f} | "
          f"CoP [{np.nanmin(la['cop']):.3f}, {np.nanmax(la['cop']):.3f}] | peak Fz {la['fz'].max() / (MASS * G):.2f} BW")
    print(f"  flight: barbell {np.degrees(fl['alpha0']):.2f} -> {np.degrees(fl['alpha_end']):.2f} deg | "
          f"rho {fl['X'][1].min():.2f}..{fl['X'][1].max():.2f}")
    print(f"  touch-down: leg {np.degrees(r['th_td']):.2f} deg, {r['phi_td']:.3f} m (mirror would be "
          f"{-np.degrees(la['X'][0, e]):.2f} deg, {la['X'][1, e]:.3f} m) | foot {r['land_offset']:.3f} m ahead of the CoM "
          f"(mirror {la['p'][e, 0]:.3f}; capture point {cp:.3f}, stoppable for [{cp - COP_RANGE[1]:.3f}, {cp - COP_RANGE[0]:.3f}]) | "
          f"CoM v ({ld['v'][0, 0]:.3f}, {ld['v'][0, 1]:.3f}) m/s | foot x {la['p'][e, 0] + la['v'][e, 0] * r['t_f'] + r['land_offset']:.3f} m")
    print(f"  landing: peak Fz {ld['fz'].max() / (MASS * G):.2f} BW | CoP [{np.nanmin(ld['cop']):.3f}, {np.nanmax(ld['cop']):.3f}] m "
          f"(limits {COP_RANGE}) | max |Fx/Fz| {np.abs(ld['fx'][on] / ld['fz'][on]).max():.2f} (mu {MU}) | "
          f"leg min {ld['X'][1].min():.3f} m | L range [{ld['L'].min():.1f}, {ld['L'].max():.1f}] | "
          f"end CoM ({ld['p'][e, 0]:.3f}, {ld['p'][e, 1]:.3f}), |v| {np.linalg.norm(ld['v'][e]):.1e}")
    print(f"  swing: leg {np.degrees(r['th_lo']):.2f} -> {np.degrees(r['th_td']):.2f} deg, swing {np.degrees(r['swing']):.2f} deg, "
          f"mean rate {r['swing_rate']:.3f} rad/s | omega_max {r['omega_max']} | active: {active(r)}")


def plot(r: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    la, fl, ld, l = r, r["flight"], r["landing"], r["l_jump"]
    t, tF = la["t"], la["T"] + fl["t"]
    tD = tF[-1] + ld["t"]
    pF = la["p"][-1] + np.outer(fl["t"], la["v"][-1]) + np.outer(fl["t"] ** 2, [0, -G / 2])     # ballistic CoM
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
    for c, lab in ((0, "x"), (1, "z")):
        ax[0, 0].plot(np.r_[t, tF, tD], np.r_[la["p"][:, c], pF[:, c], ld["p"][:, c] + (l if c == 0 else 0)], label=lab)
    ax[0, 0].set_title("CoM position [m]"); ax[0, 0].legend()
    z = np.zeros_like(tF)
    ax[0, 1].plot(np.r_[t, tF, tD], np.r_[la["fz"], z, ld["fz"]] / (MASS * G), label="Fz")
    ax[0, 1].plot(np.r_[t, tF, tD], np.r_[la["fx"], z, ld["fx"]] / (MASS * G), label="Fx")
    ax[0, 1].set_title("GRF [body weight]"); ax[0, 1].legend()
    ax[0, 2].plot(t, la["cop"], "C0", label="CoP"); ax[0, 2].plot(tD, ld["cop"], "C0")
    ax[0, 2].plot(t, la["p"][:, 0], "C1--", label="CoM x (rel. to foot)"); ax[0, 2].plot(tD, ld["p"][:, 0], "C1--")
    for c in COP_RANGE:
        ax[0, 2].axhline(c, color="k", lw=0.8, ls=":")
    ax[0, 2].set_title("CoP x rel. to the support foot [m]"); ax[0, 2].legend()
    ax[1, 0].plot(np.r_[t, tF, tD], np.r_[la["L"], np.full_like(tF, fl["L"]), ld["L"]])
    ax[1, 0].set_title("CAM L [kg m^2/s]")
    ax[1, 1].plot(np.r_[t, tF, tD], np.r_[la["rho"], fl["X"][1], ld["rho"]])
    for c in RHO_RANGE:
        ax[1, 1].axhline(c, color="k", lw=0.8, ls=":")
    ax[1, 1].set_title("inertia rho [kg m^2]")
    ax[1, 2].plot(t, np.degrees(la["X"][0]), "C0", label="leg angle"); ax[1, 2].plot(tD, np.degrees(ld["X"][0]), "C0")
    ax[1, 2].plot(np.r_[t, tF, tD], np.degrees(np.r_[la["X"][0] + la["X"][2], fl["X"][0], ld["X"][0] + ld["X"][2]]),
                  "C1--", label="barbell abs.")
    ax[1, 2].set_title("angles [deg]"); ax[1, 2].legend()
    for a in ax.ravel():
        a.axvline(la["T"], color="gray", lw=0.8); a.axvline(tF[-1], color="gray", lw=0.8); a.set_xlabel("t [s]"); a.grid(alpha=0.3)
    fig.tight_layout(); path.parent.mkdir(exist_ok=True); fig.savefig(path, dpi=130)


if __name__ == "__main__":
    h_jump, l_jump = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (0.10, 0.40)
    w = float(sys.argv[3]) if len(sys.argv) > 3 else None
    r = solve(h_jump, l_jump, omega_max=w)
    report(r)
    plot(r, ROOT / "results" / "stage1_srmp_landing_swing.png")

    ld, tol = r["landing"], 1e-4
    assert r["ok"]
    for ph in (r, ld):                                                                                   # CoP in foot
        assert np.nanmin(ph["cop"]) >= COP_RANGE[0] - tol and np.nanmax(ph["cop"]) <= COP_RANGE[1] + tol
    assert abs(r["v"][-1, 1] - r["vz_exp"]) < 1e-6                                                       # take-off vz
    assert abs(r["p"][-1, 0] + r["v"][-1, 0] * r["t_f"] + r["land_offset"] - l_jump) < 1e-6              # jump distance
    assert abs(r["p"][-1, 1] + r["vz_exp"] * r["t_f"] - G / 2 * r["t_f"] ** 2 - ld["p"][0, 1]) < 1e-6    # foot meets floor
    assert ld["fz"].min() > -1e-3 and np.all(np.abs(ld["fx"]) <= MU * ld["fz"] + 1e-3)                   # push only, no slip
    assert np.linalg.norm(ld["v"][-1]) < 1e-6 and np.allclose(ld["p"][-1], P0, atol=1e-6)                # stopped in crouch
    assert w is None or r["swing_rate"] <= w + tol                                                       # swing limit
    print("Stage 1 + landing gate: PASS")
