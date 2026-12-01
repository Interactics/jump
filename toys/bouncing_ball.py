"""Bouncing ball as a hybrid system: the five pieces, simulated, then used in a multi-phase TO.

Hybrid system (see Obsidian note 005):
    mode     one mode: flight
    domain   D = {z >= 0}
    flow     x' = vx, z' = vz, vx' = 0, vz' = -g
    guard    G = {z = 0, vz < 0}               (touch-down: state based, like the robot's landing)
    reset    vz+ = -e vz-, everything else same (impact map of a point mass on a rigid floor)

Part 1 simulates it with event detection and checks the bounce times against the closed form.
Part 2 is the same structure the jump TO uses: phase 1 -> reset -> phase 2, free phase times,
guard as a terminal constraint, reset as the phase link. It finds the cheapest throw that lands
at x = D on the second touch-down and checks it against the closed form.

    python toys/bouncing_ball.py      # prints, saves toys/bouncing_ball.png, asserts
"""
from pathlib import Path

import casadi as ca
import matplotlib
import numpy as np
from scipy.integrate import solve_ivp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

G, E = 9.81, 0.8                                   # gravity, coefficient of restitution


def flow(t, s):                                    # s = (x, z, vx, vz)
    return [s[2], s[3], 0.0, -G]


def guard(t, s):                                   # zero when the ball reaches the floor
    return s[1]
guard.terminal, guard.direction = True, -1         # stop the integration, only when falling (vz < 0)


def reset(s):
    return np.array([s[0], 0.0, s[2], -E * s[3]])


# ---------------- Part 1: simulation (flow -> guard -> reset -> flow ...) ----------------
def simulate(s0, t_end=5.0, v_stop=1e-2):
    ts, ss, hits, t0 = [], [], [], 0.0
    while t0 < t_end:
        sol = solve_ivp(flow, (t0, t_end), s0, events=guard, max_step=1e-3, rtol=1e-10, atol=1e-12)
        ts.append(sol.t); ss.append(sol.y)
        if sol.status != 1:                         # no event: ran to t_end
            break
        t0, s_minus = sol.t_events[0][0], sol.y_events[0][0]
        hits.append((t0, s_minus[3]))
        s0 = reset(s_minus)
        if abs(s0[3]) < v_stop:                     # ponytail: stop near Zeno (infinite bounces in finite time); with v_stop 1e-3 the event detection chatters once flights get shorter than about 1 ms
            break
    return np.concatenate(ts), np.concatenate(ss, axis=1), np.array(hits)


H0, VX0 = 1.0, 0.5
t, s, hits = simulate([0.0, H0, VX0, 0.0])
v1, t1 = np.sqrt(2 * G * H0), np.sqrt(2 * H0 / G)
t_exact = t1 + np.r_[0, np.cumsum(2 * v1 * E ** np.arange(1, len(hits)) / G)]   # flight k lasts 2 e^k v1 / g
t_zeno = t1 + 2 * v1 * E / (G * (1 - E))                                        # sum of all flights
print(f"Part 1: {len(hits)} bounces, first at {hits[0, 0]:.4f} s (exact {t1:.4f}), "
      f"max bounce-time error {np.abs(hits[:, 0] - t_exact).max():.1e} s, Zeno time {t_zeno:.3f} s")
assert np.allclose(hits[:, 0], t_exact, atol=1e-6)
assert s[1].min() > -1e-9                          # never leaves the domain z >= 0


# ---------------- Part 2: multi-phase TO through the reset ----------------
D, N = 2.0, 20                                     # target: second touch-down at x = D


def trapezoid(o, X, T):                            # flow as defect constraints on one phase
    h = T / N
    for k in range(N):
        f0, f1 = ca.vertcat(*flow(0, X[:, k])), ca.vertcat(*flow(0, X[:, k + 1]))
        o.subject_to(X[:, k + 1] == X[:, k] + h / 2 * (f0 + f1))


o = ca.Opti()
X1, X2 = o.variable(4, N + 1), o.variable(4, N + 1)
T1, T2 = o.variable(), o.variable()
for X, T in ((X1, T1), (X2, T2)):
    trapezoid(o, X, T)
    o.subject_to(X[1, :] >= 0)                     # domain
    o.subject_to(X[1, -1] == 0)                    # guard: the phase ends on the floor ...
    o.subject_to(X[3, -1] <= 0)                    # ... while falling
    o.subject_to(o.bounded(0.05, T, 3.0))
o.subject_to(X1[:2, 0] == 0)                       # thrown from the origin
o.subject_to(X2[:, 0] == ca.vertcat(X1[0, -1], 0, X1[2, -1], -E * X1[3, -1]))   # reset as the phase link
o.subject_to(X2[0, -1] == D)                       # land at the target
o.minimize(ca.sumsqr(X1[2:, 0]))                   # cheapest throw: |v0|^2
o.set_initial(T1, 0.5); o.set_initial(T2, 0.5)
o.set_initial(X1[3, :], 1.0); o.set_initial(X1[2, :], 1.0); o.set_initial(X2[2, :], 1.0)
o.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes"})
sol = o.solve()
v0 = sol.value(X1[2:, 0])
v_exact = np.sqrt(G * D / (2 * (1 + E)))           # vx = vz0 = sqrt(gD / (2(1 + e))) minimizes |v0|^2
print(f"Part 2: {sol.stats()['iter_count']} iters | v0 = ({v0[0]:.4f}, {v0[1]:.4f}) m/s (exact {v_exact:.4f} each) | "
      f"T1 {sol.value(T1):.4f} s, T2 {sol.value(T2):.4f} s (ratio {sol.value(T2) / sol.value(T1):.3f} = e) | "
      f"bounce at x {sol.value(X1[0, -1]):.4f} m")
assert np.allclose(v0, v_exact, atol=1e-6)
assert np.isclose(sol.value(T2) / sol.value(T1), E)

# ---------------- plot ----------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(t, s[1]); ax[0].set(title="Part 1: z(t), flow + guard", xlabel="t [s]", ylabel="z [m]")
ax[1].plot(t, s[3]); ax[1].set(title="Part 1: vz(t), jumps at each reset", xlabel="t [s]", ylabel="vz [m/s]")
for th, vm in hits:
    ax[1].plot([th, th], [vm, -E * vm], "r:", lw=0.8)
ax[1].axvline(t_zeno, color="gray", ls="--", label=f"Zeno time {t_zeno:.2f} s"); ax[1].legend()
for X, c in ((X1, "C0"), (X2, "C1")):
    ax[2].plot(sol.value(X[0, :]), sol.value(X[1, :]), "o-", c=c, ms=3)
ax[2].plot(sol.value(X1[0, -1]), 0, "rx", ms=10, label="reset (bounce)")
ax[2].plot(D, 0, "k*", ms=12, label="target")
ax[2].set(title="Part 2: TO, phase 1 -> reset -> phase 2", xlabel="x [m]", ylabel="z [m]"); ax[2].legend()
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)
