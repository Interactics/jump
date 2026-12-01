"""Toy 4: the T-ASE three-step idea on a planar 3-link "robot", launch only (crouch -> take-off).

    Step 1  simple model, cheap NLP   point mass + flywheel; jerk input; CoP in the foot; take-off velocity
                                      -> references: CoM c(t), CAM L(t), launch duration T
    Step 2  whole body, no NLP        per time step, joint accelerations that follow Step 1's CoM and CAM
                                      (least squares + integration) -> a joint trajectory = initial guess
    Step 3  whole body, NLP           same constraints as Step 1 but on the real kinematics; L = L_ref (hard),
                                      CoM velocity tracked (soft). Solved twice: from a held crouch, and from Step 2.

Whole body: shank, thigh, trunk on a pinned ankle. q = absolute link angles from vertical, + = lean forward.
Ground force is not a variable: F = M (c'' + g) and L' = (p_cop - c) x F (centroidal dynamics, [T] Eq. 49).
Left out on purpose: flight phase and inertia shaping (SRMP barbell radius), landing, torque limits.

    python toys/three_step.py        # prints iterations / times, saves toys/three_step.png
"""

import sys
import time
from pathlib import Path

import casadi as ca
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from humanoid_jump.collocation import trapezoid  # noqa: E402

G, H_JUMP, L_JUMP, N = 9.81, 0.10, 0.40, 40      # apex rise above take-off [m], foot travel [m], intervals
VZ = np.sqrt(2 * G * H_JUMP)                      # take-off vz  (Eq. 18)
T_F = 2 * VZ / G                                  # flight time, flat ground
LEN, MI, CF = np.array([0.42, 0.42, 0.50]), np.array([6.0, 12.0, 42.0]), np.array([0.5, 0.5, 0.4])
INER, M = MI * LEN**2 / 12, MI.sum()             # link inertia about its CoM, total mass
COP, MU = (-0.05, 0.15), 0.7                      # CoP range relative to the ankle (heel, toe) [m], friction
W_T = 10.0                                        # Step 1 time weight
Q0 = np.array([0.7, -0.7, 0.5])                   # crouch


# ---------- whole-body kinematics (CasADi symbols -> functions) ----------
def _kinematics():
    q, dq, ddq = ca.SX.sym("q", 3), ca.SX.sym("dq", 3), ca.SX.sym("ddq", 3)
    joint, coms = ca.SX.zeros(2), []
    for i in range(3):
        e = ca.vertcat(ca.sin(q[i]), ca.cos(q[i]))           # (x, z) unit vector along link i
        coms.append(joint + CF[i] * LEN[i] * e)
        joint = joint + LEN[i] * e
    c = sum(MI[i] * coms[i] for i in range(3)) / M
    dc = ca.jtimes(c, q, dq)
    cross = lambda a, b: a[1] * b[0] - a[0] * b[1]           # noqa: E731  (r x v)_y = z vx - x vz
    L = sum(MI[i] * cross(coms[i] - c, ca.jtimes(coms[i], q, dq) - dc) + INER[i] * dq[i] for i in range(3))
    ddc = ca.jtimes(dc, q, dq) + ca.jtimes(dc, dq, ddq)       # c'' = J q'' + J' q'
    dL = ca.jtimes(L, q, dq) + ca.jtimes(L, dq, ddq)
    pts = ca.horzcat(ca.SX.zeros(2), *[sum(LEN[j] * ca.vertcat(ca.sin(q[j]), ca.cos(q[j])) for j in range(i + 1)) for i in range(3)])
    A = ca.jacobian(ca.vertcat(ddc, dL), ddq)                 # tasks = A q'' + b   (Step 2)
    b = ca.substitute(ca.vertcat(ddc, dL), ddq, ca.SX.zeros(3))
    return (ca.Function("cen", [q, dq, ddq], [c, dc, ddc, L, dL]), ca.Function("task", [q, dq], [A, b]),
            ca.Function("pts", [q], [pts]))


CEN, TASK, PTS = _kinematics()


def ground(c, ddc, dL, o=None):
    """Centroidal dynamics -> (Fx, Fz, CoP*Fz). Adds Fz >= 0, friction and CoP rows when o is an Opti."""
    Fx, Fz = M * ddc[0], M * (ddc[1] + G)
    copFz = c[0] * Fz - c[1] * Fx - dL                         # from L' = (p_cop - c) x F   (Eqs. 21-22)
    if o is not None:
        o.subject_to(Fz >= 0)
        o.subject_to(ca.fabs(Fx) <= MU * Fz)
        o.subject_to(o.bounded(COP[0] * Fz, copFz, COP[1] * Fz))
    return Fx, Fz, copFz


def takeoff(o, c, dc, ddc, dL):
    o.subject_to(dc[1] == VZ)                                  # Eq. 18: take-off vz
    o.subject_to(ddc == ca.vertcat(0, -G))                     # Eq. 18: GRF = 0
    o.subject_to(dL == 0)                                      # Eq. 19
    o.subject_to(2 * c[0] + dc[0] * T_F == L_JUMP)             # Eq. 17: mirrored landing posture -> foot travels L_JUMP


def ipopt(o):
    o.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": 3000})
    t0 = time.perf_counter()
    try:
        sol, ok = o.solve(), True
        val = sol.value
    except RuntimeError:
        ok, val = False, o.debug.value
    return val, ok, o.stats()["iter_count"], time.perf_counter() - t0


# ---------- Step 1: point mass + flywheel ----------
def step1():
    IW = 4.0                                                   # flywheel inertia [kg m^2]; L = IW * w'
    o = ca.Opti()
    X, U, T = o.variable(9, N + 1), o.variable(3, N + 1), o.variable()   # X = [cx cz w, vel, acc], U = jerks
    trapezoid(o, lambda x, u: ca.vertcat(x[3:9], u), X, U, T / N)
    c0 = np.ravel(CEN(Q0, 0, 0)[0])
    o.subject_to(X[:, 0] == np.r_[c0, 0, np.zeros(6)])
    o.subject_to(o.bounded(0.3, T, 1.5))
    J = 0
    for k in range(N + 1):
        c, dc, ddc, L, dL = X[0:2, k], X[3:5, k], X[6:8, k], IW * X[5, k], IW * X[8, k]
        ground(c, ddc, dL, o)
        # Leg reach stands in for the joints. 0.86 (fully straight) is not reachable with the trunk leaning: Step 2 then
        # runs into the straight knee, loses the take-off velocity and Step 3 from it fails (3000 iters).
        o.subject_to(o.bounded(0.60**2, ca.sumsqr(c), 0.82**2))
        J += 1e-5 * ca.sumsqr(U[:, k]) + 1e-2 * dL**2 + 1e-2 * L**2
    k = N
    takeoff(o, X[0:2, k], X[3:5, k], X[6:8, k], IW * X[8, k])
    # Without a time cost the launch stretches to the upper bound (node sums with fixed N make slow motion cheap):
    # the same thing happened in the real Stage 1 with the paper's W_t (CLAUDE.md, difference #7).
    o.minimize(J + W_T * T**2)
    o.set_initial(X, np.tile(np.r_[c0, 0, np.zeros(6)][:, None], N + 1))
    o.set_initial(T, 0.6)
    val, ok, it, s = ipopt(o)
    Xs, Ts = val(X), float(val(T))
    return dict(ok=ok, iters=it, s=s, T=Ts, t=np.linspace(0, Ts, N + 1), c=Xs[0:2].T, dc=Xs[3:5].T, ddc=Xs[6:8].T,
                L=IW * Xs[5], dL=IW * Xs[8])


# ---------- Step 2: follow Step 1 with the whole body (no optimization) ----------
def step2(ref, dt=1e-3):
    """q'' = argmin |A q'' + b - y|^2 + 1e-3 |q'' - posture|^2,  y = reference + PD on the task error. ([T] uses a QP
    with torque / friction / CoP bounds; this is unconstrained least squares.)"""
    q, dq = Q0.copy(), np.zeros(3)
    f = lambda Y, t: np.array([np.interp(t, ref["t"], y) for y in np.atleast_2d(Y.T)])  # noqa: E731
    out = {"q": [], "dq": [], "ddq": []}
    for t in np.arange(0, ref["T"] + dt / 2, dt):
        c, dc, _, L, _ = (np.ravel(v) for v in CEN(q, dq, 0))
        y = np.r_[f(ref["ddc"], t) + 400 * (f(ref["c"], t) - c) + 40 * (f(ref["dc"], t) - dc),
                  f(ref["dL"], t) + 40 * (f(ref["L"], t) - L)]
        A, b = (np.array(v) for v in TASK(q, dq))
        post = 25 * (Q0 - q) - 10 * dq
        lam = 1e-3
        ddq = np.linalg.lstsq(np.r_[A, np.sqrt(lam) * np.eye(3)], np.r_[y - b.ravel(), np.sqrt(lam) * post], rcond=None)[0]
        for k, v in zip(out, (q, dq, ddq)):
            out[k].append(v.copy())
        dq += ddq * dt; q += dq * dt                            # semi-implicit Euler
    tt = np.arange(len(out["q"])) * dt
    return {k: np.array([np.interp(ref["t"], tt, np.array(v)[:, i]) for i in range(3)]) for k, v in out.items()}


# ---------- Step 3: whole-body NLP ----------
def step3(ref, guess=None):
    o = ca.Opti()
    X, U = o.variable(9, N + 1), o.variable(3, N + 1)           # X = [q, q', q''], U = joint jerk
    trapezoid(o, lambda x, u: ca.vertcat(x[3:9], u), X, U, ref["T"] / N)   # duration fixed by Step 1
    o.subject_to(X[:, 0] == np.r_[Q0, np.zeros(6)])
    J = 0
    for k in range(N + 1):
        q = X[0:3, k]
        c, dc, ddc, L, dL = CEN(q, X[3:6, k], X[6:9, k])
        ground(c, ddc, dL, o)
        o.subject_to(L == ref["L"][k])                          # hard CAM (Eq. 47)
        o.subject_to(o.bounded(-0.6, q[0], 1.0))                # ankle
        o.subject_to(o.bounded(0.0, q[0] - q[1], 2.5))          # knee, no hyperextension
        o.subject_to(o.bounded(-0.3, q[2] - q[1], 2.2))         # hip
        J += 1e-6 * ca.sumsqr(U[:, k]) + ca.sumsqr(dc - ref["dc"][k])   # soft CoM-velocity tracking
    takeoff(o, c, dc, ddc, dL)
    o.minimize(J)
    if guess is None:                                           # naive: hold the crouch
        o.set_initial(X, np.tile(np.r_[Q0, np.zeros(6)][:, None], N + 1))
    else:
        o.set_initial(X, np.r_[guess["q"], guess["dq"], guess["ddq"]])
        o.set_initial(U, np.gradient(guess["ddq"], ref["t"], axis=1))
    val, ok, it, s = ipopt(o)
    Xs = val(X)
    return dict(ok=ok, iters=it, s=s, q=Xs[0:3], dq=Xs[3:6], ddq=Xs[6:9])


def centroidal(tr):
    v = [[np.ravel(x) for x in CEN(tr["q"][:, k], tr["dq"][:, k], tr["ddq"][:, k])] for k in range(tr["q"].shape[1])]
    c, dc, ddc, L, dL = (np.array([vk[i] for vk in v]) for i in range(5))
    Fx, Fz, copFz = ground(c.T, ddc.T, dL.ravel())
    cop = np.where(Fz > 0.05 * M * G, copFz / np.maximum(Fz, 1e-6), np.nan)   # undefined once the foot unloads
    return dict(c=c, dc=dc, L=L.ravel(), cop=cop, Fz=Fz / (M * G))


def plot(ref, g2, s3, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, c2, c3 = ref["t"], centroidal(g2), centroidal(s3)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    a = ax[0, 0]
    for k in np.linspace(0, N, 6).astype(int):
        P = np.array(PTS(s3["q"][:, k]))
        a.plot(P[0], P[1], "o-", color=plt.cm.viridis(k / N), lw=2)
    ce = c3["c"][-1]
    tf = np.linspace(0, T_F, 30)
    a.plot(c3["c"][:, 0], c3["c"][:, 1], "r-", label="CoM, Step 3")
    a.plot(ce[0] + c3["dc"][-1, 0] * tf, ce[1] + VZ * tf - G / 2 * tf**2, "r:", label="ballistic flight")
    a.plot([COP[0], COP[1]], [0, 0], "k-", lw=5, label="foot")
    a.set_xlim(-0.35, 0.65); a.set_ylim(-0.05, 1.3); a.set_aspect("equal")
    a.set_title("Step 3 poses (dark = start)"); a.legend(fontsize=7, loc="upper left")
    panels = (("CoM vx [m/s]", ref["dc"][:, 0], c2["dc"][:, 0], c3["dc"][:, 0]),
              ("CoM vz [m/s]", ref["dc"][:, 1], c2["dc"][:, 1], c3["dc"][:, 1]),
              ("CAM L [kg m²/s]", ref["L"], c2["L"], c3["L"]),
              ("CoP x [m]", None, c2["cop"], c3["cop"]),
              ("ground Fz [BW]", None, c2["Fz"], c3["Fz"]))
    for a, (title, r1, r2, r3) in zip(ax.ravel()[1:], panels):
        if r1 is not None:
            a.plot(t, r1, "k--", label="Step 1 (reference)")
        a.plot(t, r2, color="C1", alpha=0.8, label="Step 2 (guess)")
        a.plot(t, r3, color="C0", label="Step 3 (result)")
        a.set_title(title); a.set_xlabel("t [s]"); a.grid(alpha=0.3)
    for y in COP:
        ax[1, 1].axhline(y, color="gray", lw=0.8)
    ax[0, 1].legend(fontsize=8)
    fig.suptitle(f"Three-step toy: launch for h {H_JUMP} m, foot travel {L_JUMP} m")
    fig.tight_layout(); fig.savefig(path, dpi=110)


if __name__ == "__main__":
    r1 = step1()
    print(f"Step 1 (point mass + flywheel): ok={r1['ok']} {r1['iters']} iters, {r1['s']:.2f} s | T {r1['T']:.3f} s, "
          f"take-off v ({r1['dc'][-1, 0]:.3f}, {r1['dc'][-1, 1]:.3f}) m/s, L {r1['L'][-1]:.2f}")
    t0 = time.perf_counter(); g2 = step2(r1); s2 = time.perf_counter() - t0
    c2 = centroidal(g2)
    print(f"Step 2 (least squares, no NLP): {s2:.2f} s | take-off v ({c2['dc'][-1, 0]:.3f}, {c2['dc'][-1, 1]:.3f}) "
          f"(no limits enforced: CoP {np.nanmin(c2['cop']):.3f}..{np.nanmax(c2['cop']):.3f} m, peak Fz {c2['Fz'].max():.2f} BW)")
    naive, warm = step3(r1), step3(r1, g2)
    for tag, r in (("from held crouch", naive), ("from Step 2", warm)):
        print(f"Step 3 {tag:17s}: ok={r['ok']} {r['iters']:4d} iters, {r['s']:.2f} s")
    c3 = centroidal(warm)
    print(f"Step 3 result: take-off v ({c3['dc'][-1, 0]:.3f}, {c3['dc'][-1, 1]:.3f}) m/s, L {c3['L'][-1]:.2f}, "
          f"CoP {np.nanmin(c3['cop']):.3f}..{np.nanmax(c3['cop']):.3f} m, peak Fz {c3['Fz'].max():.2f} BW")
    plot(r1, g2, warm, Path(__file__).with_suffix(".png"))
    assert r1["ok"] and warm["ok"] and abs(c3["dc"][-1, 1] - VZ) < 1e-4
    assert abs(2 * c3["c"][-1, 0] + c3["dc"][-1, 0] * T_F - L_JUMP) < 1e-4
