"""Exercise 2 — compliance (impedance) control of a landing, CoM height only.

Task
    H1-2 (67 kg) touches down with its CoM at z 0.93 m, falling at 1.35 m/s.
    The legs push with an impedance law (sim/landing.py, [TRO] Eq. 12). Choose the stiffness.
    Two walls:
      * too soft  -> the CoM sinks below the deepest crouch (Z_MIN): the legs bottom out
      * too stiff -> the ground force exceeds what the joints can give (F_MAX_BW)
    Find the band of stiffness between the two walls, by simulation, and check it against theory.

Model (per unit mass, gravity compensated, spring anchored at the touch-down height)
    F = m (g + kp (Z0 - z) - kd zdot),   F >= 0 (the ground can only push)
    m zddot = F - m g
    Critical damping throughout: kp = w^2, kd = 2 w  (w = natural frequency)

How to work
    0. Fill PREDICT first, by hand, before running anything.
    1. Do TODO 1 ... 5 in order. Each one is a few lines. Replace the `raise NotImplementedError`.
    2. Run:  python toys/ex2_compliance.py
       The checks run in TODO order; the first failing one tells you where to look.
    3. Do not open toys/compliance_landing.py until all checks pass: it contains most of the solution.
"""

import numpy as np

M, G = 67.0, 9.81
Z0, V0 = 0.93, -1.35          # touch-down height [m] and vertical speed [m/s]
Z_MIN = 0.62                  # deepest crouch [m]
F_MAX_BW = 3.0                # ground force the legs can give [body weights] (ponytail: a round number, not H1-2's torque limits)
DT, T = 1e-4, 2.0             # time step and simulated time after touch-down [s]

# ---- 0. predictions (fill by hand before running; None = skipped) ----
PREDICT = dict(
    t_peak=None,              # when is the ground force largest? ("at touch-down", "at the lowest point", ...)
    kp_or_kd=None,            # which gain sets that peak force: "kp", "kd" or "both"
    w_lo=None,                # softest w that does not bottom out [rad/s]
    w_hi=None,                # stiffest w that stays below F_MAX_BW [rad/s]
)


def force(z, v, kp, kd):
    """TODO 1: ground force [N] of the impedance law above, clipped at 0 from below.
    z: CoM height [m], v: CoM vertical velocity [m/s]."""
    raise NotImplementedError("TODO 1")


def simulate(kp, kd):
    """TODO 2: simulate from touch-down (z = Z0, v = V0) for T seconds with step DT.
    Semi-implicit Euler, in this order each step:  F = force(z, v);  v += (F/M - G) DT;  z += v DT.
    Store z, v, F after each step. Return three numpy arrays (z, v, F), each of length int(T / DT)."""
    raise NotImplementedError("TODO 2")


def metrics(z, F):
    """TODO 3: return (peak force in body weights, stroke in m). stroke = how far the CoM sinks below Z0."""
    raise NotImplementedError("TODO 3")


def peak_force_theory(w):
    """TODO 4: peak ground force in body weights for critical damping (kp = w^2, kd = 2w), from the formula,
    without simulating. Hint: look at your answer to PREDICT['t_peak'] and evaluate force() there by hand."""
    raise NotImplementedError("TODO 4")


def feasible_band(ws):
    """TODO 5: for each w in ws (ascending), simulate with kp = w^2, kd = 2w and keep the w that satisfy both walls:
    lowest CoM >= Z_MIN and peak force <= F_MAX_BW. Return (smallest kept w, largest kept w)."""
    raise NotImplementedError("TODO 5")


# ======================= given: grading (no need to edit) =======================
def _check(name, ok, info=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:44s} {info}")
    assert ok, f"{name}: {info}"


def check():
    print("Exercise 2")
    # TODO 1
    _check("TODO 1: weight only (kp = kd = 0)", np.isclose(force(0.8, -1.0, 0, 0), M * G), f"{force(0.8, -1.0, 0, 0):.1f} N")
    _check("TODO 1: damper pushes when falling", np.isclose(force(Z0, -1.0, 0, 10), M * (G + 10)), "")
    _check("TODO 1: never pulls", force(Z0 + 1, 0.0, 100, 0) == 0.0, f"{force(Z0 + 1, 0.0, 100, 0)}")
    # TODO 2: no gains -> the force carries the weight exactly, the CoM keeps falling at V0
    z, v, F = simulate(0, 0)
    n = int(T / DT)
    _check("TODO 2: array lengths", len(z) == len(v) == len(F) == n, f"{len(z)}, {len(v)}, {len(F)} (want {n})")
    _check("TODO 2: kp = kd = 0 falls at constant speed", np.allclose(z, Z0 + V0 * DT * np.arange(1, n + 1)), f"z_end {z[-1]:.4f}")
    # TODO 2: critical damping has a closed form: z = Z0 + V0 t exp(-w t)
    w = 6.0
    z, v, F = simulate(w * w, 2 * w)
    t = DT * np.arange(1, n + 1)
    err = np.abs(z - (Z0 + V0 * t * np.exp(-w * t))).max()
    _check("TODO 2: matches the closed form (w = 6)", err < 1e-3, f"max error {err:.1e} m")
    # TODO 3
    pk, st = metrics(z, F)
    st_exact = -V0 / (w * np.e)                    # max of |V0| t exp(-w t) at t = 1/w
    _check("TODO 3: stroke", abs(st - st_exact) < 1e-3, f"{st:.4f} m (exact {st_exact:.4f})")
    _check("TODO 3: peak force", np.isclose(pk, F.max() / (M * G)), f"{pk:.3f} BW")
    # TODO 4
    for w in (2.0, 6.0, 20.0):
        pk_sim = metrics(*simulate(w * w, 2 * w)[::2])[0]
        _check(f"TODO 4: theory vs simulation (w = {w:g})", abs(peak_force_theory(w) - pk_sim) < 0.02,
               f"{peak_force_theory(w):.3f} vs {pk_sim:.3f} BW")
    # TODO 5: the band has closed-form edges too
    lo, hi = feasible_band(np.arange(0.5, 12.0, 0.01))
    lo_exact, hi_exact = -V0 / (np.e * (Z0 - Z_MIN)), (F_MAX_BW - 1) * G / (2 * -V0)
    _check("TODO 5: soft wall (no bottoming out)", abs(lo - lo_exact) < 0.03, f"w_lo {lo:.2f} (theory {lo_exact:.2f})")
    _check("TODO 5: stiff wall (force limit)", abs(hi - hi_exact) < 0.03, f"w_hi {hi:.2f} (theory {hi_exact:.2f})")

    print("\n  your predictions vs result:")
    got = dict(t_peak="at touch-down (t = 0)", kp_or_kd="kd (kp term is 0 at touch-down)",
               w_lo=f"{lo:.2f}", w_hi=f"{hi:.2f}")
    for k, val in PREDICT.items():
        print(f"    {k:9s} predicted {val!s:24s} result {got[k]}")
    print("\nAll checks pass. Next: the real controller uses kp 80, kd 22 with the set-point 15 cm BELOW Z0."
          "\n  Is w = sqrt(80) inside your band? Change Z0 - z in force() to (0.78 - z) and explain the difference.")


if __name__ == "__main__":
    check()
