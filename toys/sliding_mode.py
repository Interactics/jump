"""Sliding mode control on a double integrator with an unknown bounded disturbance (solution of ex3_sliding_mode.py).

Plant: x'' = u + d(t), |d| <= D (d unknown to the controller). Track r(t) = A sin(w t).
  e = x - r,  lam = e' + c e            (sliding surface; lam = 0  =>  e = e0 exp(-c t))
  u = u_eq - eps * s(lam)               u_eq = r'' - c e'  (makes lam' = 0 when d = 0)
  s = sign (SMC) or lam / (|lam| + delta) (QSM, boundary layer)
Then lam' = d - eps s(lam): with eps > D, lam reaches 0 within |lam0| / (eps - D).

    python toys/sliding_mode.py
"""
import numpy as np

C, EPS, D, DELTA = 5.0, 2.0, 1.0, 0.05
A, W, DT, T = 0.5, 1.0, 1e-3, 6.0
X0 = (1.0, 0.0)                                   # start 1 m off the reference


def ref(t):
    return A * np.sin(W * t), A * W * np.cos(W * t), -A * W**2 * np.sin(W * t)


def dist(t):
    return D * np.sin(7 * t)                       # unknown to the controller, |d| <= D


def surface(e, ed):
    return ed + C * e


def u_eq(e, ed, rdd):
    return rdd - C * ed


def switch(lam, kind):
    return np.sign(lam) if kind == "smc" else lam / (abs(lam) + DELTA)


def control(t, x, xd, kind):
    r, rd, rdd = ref(t)
    e, ed = x - r, xd - rd
    lam = surface(e, ed)
    return u_eq(e, ed, rdd) - EPS * switch(lam, kind), e, lam


def simulate(kind):
    x, xd = X0
    log = []
    for k in range(int(T / DT)):
        t = k * DT
        u, e, lam = control(t, x, xd, kind)
        xd += (u + dist(t)) * DT                   # semi-implicit Euler at 1 kHz (zero-order hold)
        x += xd * DT
        log.append((t, e, lam, u))
    return np.array(log)


if __name__ == "__main__":
    lam0 = surface(X0[0] - ref(0)[0], X0[1] - ref(0)[1])
    t_reach_bound = abs(lam0) / (EPS - D)
    for kind in ("smc", "qsm"):
        g = simulate(kind)
        t, e, lam, u = g.T
        hit = np.argmax(np.abs(lam) < 0.02)
        flips = int(np.sum(np.diff(np.sign(u)) != 0))
        tail = t > 4.0
        print(f"{kind}: reach {t[hit]:.3f} s (bound {t_reach_bound:.3f}) | max|e| after 4 s {np.abs(e[tail]).max():.2e} "
              f"| max|lam| after 4 s {np.abs(lam[tail]).max():.2e} | sign flips of u {flips}")
        assert t[hit] <= t_reach_bound + 0.01
        if kind == "qsm":                          # band: eps lam/(|lam|+delta) = D  ->  |lam| = delta D / (eps - D)
            assert np.abs(lam[tail]).max() <= 1.1 * DELTA * D / (EPS - D)
    # on the surface the error decays as exp(-c t): check from the reaching time on (SMC)
    g = simulate("smc"); t, e = g[:, 0], g[:, 1]
    k0 = np.argmax(np.abs(g[:, 2]) < 0.02); k1 = k0 + int(0.4 / DT)
    print(f"decay on the surface: e ratio over 0.4 s {e[k1] / e[k0]:.4f} vs exp(-c 0.4) {np.exp(-C * 0.4):.4f}")
    assert abs(e[k1] / e[k0] - np.exp(-C * 0.4)) < 0.02
