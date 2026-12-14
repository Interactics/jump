"""Exercise 1 — a hybrid system inside trajectory optimization (bouncing ball).

Task
    Throw a ball from the origin. It bounces once (reset: vz+ = -e vz-) and its SECOND touch-down
    must be at x = D. Find the weakest throw: minimize |v0|^2.

Structure (the same one the landing TO will use)
    phase 1 (flight)  --reset-->  phase 2 (flight)
    flow   -> trapezoid defects inside each phase
    domain -> z >= 0 on every node
    guard  -> constraint at the END of each phase: z = 0 and vz <= 0
    reset  -> equality between the end of phase 1 and the start of phase 2
    T1, T2 -> free phase durations (decision variables)

How to work
    0. Fill PREDICT first, by hand, before running anything.
    1. Do TODO 1 ... 9 in order. Each one is a few lines.
    2. Run:  python toys/ex1_ball_to.py
       check() grades the solution against an independent brute-force search. Read only its output.
    3. Do not open toys/bouncing_ball.py until all checks pass: it contains the solution.

Notation: state s = (x, z, vx, vz), X has shape (4, N + 1), column k = node k.
"""

import casadi as ca
import numpy as np

G, E, D, N = 9.81, 0.8, 2.0, 20

# ---- 0. predictions (fill by hand before running; None = skipped) ----
PREDICT = dict(
    T2_over_T1=None,      # ratio of the two flight times
    vx0_vs_vz0=None,      # "vx0 > vz0", "equal" or "vx0 < vz0" at the optimum
    x_bounce=None,        # where the bounce happens [m]
    if_E_is_0=None,       # what happens when E = 0 (one sentence)
)


def flow(s):
    """TODO 1: time derivative of s = (x, z, vx, vz) in flight. Return a casadi vector (ca.vertcat)."""
    return ca.vertcat(s[2], s[3], 0, -G)


def reset(s):
    """TODO 2: state right after the bounce, given the state s right before it."""

    result = ca.vertcat(s[0], s[1], s[2], -E*s[3])

    return result


def trapezoid(o, X, T):
    """TODO 3: add the N trapezoid defect constraints of one phase to Opti o.
    Phase duration T (a decision variable), N intervals of length h = T / N.
    Defect k:  X[:, k+1] - X[:, k] - h/2 * (flow(X[:, k]) + flow(X[:, k+1])) = 0"""

    # 할 일: Opti 객체 o에 defect 제약 N개를 추가합니다.

    # X의 크기는 (4, N+1)이고, 열 k가 노드 k의 상태입니다. X[:, k]로 꺼냅니다.
    # phase 길이는 T이고, 구간이 N개이니 한 구간의 길이는 h = T/N입니다.
    # 구간 k (k = 0 … N−1)마다 사다리꼴 규칙을 적용합니다.

    # X[:, k+1] − X[:, k] − h/2 · (flow(X[:, k]) + flow(X[:, k+1])) = 0

    # 제약은 o.subject_to(... == 0)으로 추가합니다.
    # 반환값은 없어도 됩니다. 제약이 o 안에 쌓이기만 하면 됩니다.

    h = T / N 

    for k in range(N):
        o.subject_to(X[:, k+1] - X[:, k] - h/2 * (flow(X[:, k]) + flow(X[:, k+1])) == 0)


def build():
    o = ca.Opti()
    X1, X2 = o.variable(4, N + 1), o.variable(4, N + 1)
    T1, T2 = o.variable(), o.variable()

    # TODO 4  flow:    trapezoid defects in both phases
    trapezoid(o, X1, T1)
    trapezoid(o, X2, T2)

    # TODO 5  domain:  z >= 0 on all nodes of both phases

    o.subject_to(X1[1,:] >=0)
    o.subject_to(X2[1,:] >=0)

    # TODO 6  guard:   each phase ends on the floor while falling: 
    # z = 0, vz <= 0 at the last node

    o.subject_to(X1[1,-1] == 0)
    o.subject_to(X1[3,-1] <= 0)
    o.subject_to(X2[1,-1] == 0)
    o.subject_to(X2[3,-1] <= 0)

    # TODO 7  reset:   start of phase 2 = reset(end of phase 1)

    # 할 일: "phase 2의 첫 노드 = phase 1의 마지막 노드에 리셋을 적용한 값"을 제약 하나로 겁니다.
    o.subject_to(reset(X1[:,-1]) == X2[:, 0])

    # TODO 8  ends:    thrown from (x, z) = (0, 0); second touch-down at x = D;
    #                  phase durations in [0.05, 3.0] s
#   할 일: 제약 세 종류를 겁니다.

# 출발점: phase 1의 첫 노드에서 (x, z) = (0, 0). 속도는 solver가 고를 몫이니 걸지 않습니다.
# 목표: phase 2의 마지막 노드에서 x = D.
# phase 시간 범위: T1과 T2 각각 0.05–3.0 s.

    o.subject_to(X1[:2,0] == 0)
    o.subject_to(X2[0,-1] == D)
    o.subject_to(o.bounded(0.05, T1, 3.0))
    o.subject_to(o.bounded(0.05, T2, 3.0))


    # TODO 9  cost:    o.minimize(...)   |v0|^2 = vx0^2 + vz0^2 at the first node of phase 1

    o.minimize(X1[2,0]**2 + X1[3,0]**2)

    # initial guess (given): crude on purpose; positions at 0, velocities 1, both phases 0.5 s
    o.set_initial(T1, 0.5)
    o.set_initial(T2, 0.5)
    o.set_initial(X1[2:, :], 1.0)
    o.set_initial(X2[2, :], 1.0)
    return o, X1, X2, T1, T2


# ======================= given: solve and grade (no need to edit) =======================
def solve():
    o, X1, X2, T1, T2 = build()
    o.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": 500})
    try:
        sol, ok = o.solve(), True
    except RuntimeError:
        sol, ok = o.debug, False
    v = lambda e: np.array(sol.value(e), dtype=float)  # noqa: E731
    return dict(ok=ok, iters=o.stats()["iter_count"], X1=v(X1), X2=v(X2), T1=float(v(T1)), T2=float(v(T2)))


def _brute_force():
    """Independent answer: try 20001 launch angles; for each, the speed that lands the 2nd touch-down at D."""
    best = None
    for a in np.linspace(0.01, np.pi / 2 - 0.01, 20001):
        # the 2nd touch-down distance scales with v^2: compute it for speed 1, then rescale
        vx, vz = np.cos(a), np.sin(a)
        t1 = 2 * vz / G                      # first flight (ballistic, from z = 0 to z = 0)
        t2 = 2 * E * vz / G                  # second flight starts with vz * E
        v = np.sqrt(D / (vx * (t1 + t2)))
        if best is None or v < best[0]:
            best = (v, v * vx, v * vz, v * vx * v * t1, v * t1, v * t2)   # times scale with v
    return dict(zip(("v", "vx0", "vz0", "x_bounce", "T1", "T2"), best))


def check(r):
    X1, X2, ref = r["X1"], r["X2"], _brute_force()
    tests = [
        ("solver converged", r["ok"], f"{r['iters']} iters"),
        ("domain: z >= 0 everywhere", min(X1[1].min(), X2[1].min()) > -1e-6, f"min z {min(X1[1].min(), X2[1].min()):.2e}"),
        ("guard: phases end at z = 0", abs(X1[1, -1]) < 1e-6 and abs(X2[1, -1]) < 1e-6, f"z_end {X1[1, -1]:.1e}, {X2[1, -1]:.1e}"),
        ("guard: falling at touch-down", X1[3, -1] < 0 and X2[3, -1] < 0, f"vz_end {X1[3, -1]:.3f}, {X2[3, -1]:.3f}"),
        ("reset: vz+ = -e vz-", abs(X2[3, 0] + E * X1[3, -1]) < 1e-6, f"{X2[3, 0]:.4f} vs {-E * X1[3, -1]:.4f}"),
        ("reset: x, vx continuous", abs(X2[0, 0] - X1[0, -1]) < 1e-6 and abs(X2[2, 0] - X1[2, -1]) < 1e-6, ""),
        ("start at the origin", np.allclose(X1[:2, 0], 0, atol=1e-6), ""),
        ("2nd touch-down at x = D", abs(X2[0, -1] - D) < 1e-6, f"x_end {X2[0, -1]:.4f}"),
        ("optimal throw (vs brute force)", np.allclose(X1[2:, 0], [ref["vx0"], ref["vz0"]], atol=2e-3),
         f"v0 ({X1[2, 0]:.4f}, {X1[3, 0]:.4f}) vs ({ref['vx0']:.4f}, {ref['vz0']:.4f})"),
    ]
    print(f"\nExercise 1 — {r['iters']} iters, T1 {r['T1']:.4f} s, T2 {r['T2']:.4f} s")
    for name, ok, info in tests:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} {info}")
    got = dict(T2_over_T1=f"{r['T2'] / r['T1']:.4f}", vx0_vs_vz0=f"vx0 - vz0 = {X1[2, 0] - X1[3, 0]:+.4f}",
               x_bounce=f"{X1[0, -1]:.4f} m (brute force {ref['x_bounce']:.4f})")
    print("\n  your predictions vs result:")
    for k, v in PREDICT.items():
        print(f"    {k:12s} predicted {v!s:20s} result {got.get(k, 'run it with E = 0 and see')}")
    assert all(ok for _, ok, _ in tests), "some checks failed (see above)"
    print("\nAll checks pass. Next: change E to 0 and check your 4th prediction.")


def check_parts():
    """Quick tests of TODO 1-2 alone, so errors show up in TODO order."""
    s = ca.DM([0.3, 0.0, 1.0, -2.0])
    f = np.ravel(ca.DM(flow(s)))
    assert np.allclose(f, [1.0, -2.0, 0.0, -G]), f"TODO 1: flow({list(np.ravel(s))}) gave {f}"
    r = np.ravel(ca.DM(reset(s)))
    assert np.allclose(r, [0.3, 0.0, 1.0, 2.0 * E]), f"TODO 2: reset({list(np.ravel(s))}) gave {r}"
    print("TODO 1-2 pass")
    o = ca.Opti()                                   # TODO 3 alone: one phase of 1 s from a known start
    X = o.variable(4, N + 1)
    trapezoid(o, X, 1.0)
    o.subject_to(X[:, 0] == [0, 0, 1, 5])
    o.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes"})
    end = np.ravel(o.solve().value(X[:, -1]))
    exact = [1.0, 5 - G / 2, 1.0, 5 - G]            # ballistic after 1 s
    assert np.allclose(end, exact, atol=1e-6), f"TODO 3: from (0, 0, 1, 5) after 1 s got {end}, exact {exact}"
    print("TODO 3 pass")


if __name__ == "__main__":
    check_parts()
    check(solve())
