"""Toy: compliance (impedance) control of a landing, CoM height only.

H1-2 numbers: 67 kg, CoM touches down at z 0.93 m with zdot -1.35 m/s (our h 0.10 l 0.40 jump).
The legs push with the impedance law of sim/landing.py / [TRO] Eq. 12, per unit mass:
    F = m (g + kp (z_ref - z) - kd zdot),   F >= 0 (the ground can only push)

Sweep: critical damping (kd = 2 sqrt(kp)), spring anchored at the touch-down height, stiffness varied.
    soft  -> long stroke, small force;  stiff -> short stroke, big force
    too soft -> the CoM sinks below the deepest crouch (0.62 m): the legs bottom out
Last row: the real landing controller (kp 80, kd 22, set-point 0.78 m, below touch-down).

    python toys/compliance_landing.py      # prints a table, saves toys/compliance_landing.png
"""
from pathlib import Path

import numpy as np

M, G = 67.0, 9.81
Z0, V0, Z_MIN = 0.93, -1.35, 0.62                     # touch-down height and speed, deepest crouch
DT, T = 1e-4, 2.0
RUNS = {f"w {w:g} rad/s": (w * w, 2 * w, Z0) for w in (1.5, 4.5, 9, 20, 45)}   # (kp, kd, z_ref), zeta = 1
RUNS["ours z: (80, 22), ref 0.78"] = (80, 22, 0.78)


def land(kp, kd, z_ref):
    n = int(T / DT)
    z, v, F = np.empty(n), np.empty(n), np.empty(n)
    zi, vi = Z0, V0
    for i in range(n):                                   # semi-implicit Euler
        Fi = max(0.0, M * (G + kp * (z_ref - zi) - kd * vi))
        vi += (Fi / M - G) * DT
        zi += vi * DT
        z[i], v[i], F[i] = zi, vi, Fi
    return dict(t=np.arange(n) * DT, z=z, v=v, F=F, peak=F.max() / (M * G), stroke=Z0 - z.min())


if __name__ == "__main__":
    out = {name: land(*g) for name, g in RUNS.items()}
    print(f"{'run':28s} {'kp':>7s} {'kd':>5s} {'zeta':>5s} {'peak F':>8s} {'t of peak':>9s} {'stroke':>8s}")
    for name, (kp, kd, _) in RUNS.items():
        r = out[name]
        flag = "  <- legs bottom out" if Z0 - r["stroke"] < Z_MIN else ""
        print(f"{name:28s} {kp:7.1f} {kd:5.1f} {kd / (2 * np.sqrt(kp)):5.2f} {r['peak']:6.2f} BW "
              f"{1e3 * r['t'][r['F'].argmax()]:6.0f} ms {100 * r['stroke']:6.1f} cm{flag}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, r in out.items():
        ls = "--" if name.startswith("ours") else "-"
        a.plot(r["t"], r["z"], ls, label=name)
        b.plot(r["t"], r["F"] / (M * G), ls, label=name)
    a.axhline(Z_MIN, color="r", ls=":", lw=1)
    a.text(1.3, Z_MIN + 0.005, "deepest crouch", color="r")
    a.set(xlabel="t after touch-down [s]", ylabel="CoM z [m]", title="CoM height"); a.legend(fontsize=8)
    b.set(xlabel="t after touch-down [s]", ylabel="ground force [BW]", title="Ground force", xlim=(0, 0.8))
    for ax in (a, b):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)

    # self-check 1: the trade-off: stiffer = more force, less stroke
    sweep = [out[k] for k in RUNS if k.startswith("w ")]
    assert all(a["peak"] < b["peak"] and a["stroke"] > b["stroke"] for a, b in zip(sweep, sweep[1:]))
    assert Z0 - sweep[0]["stroke"] < Z_MIN, "the softest spring should bottom out"
    # self-check 2: impulse = momentum change, int (F - m g) dt = m (v_end - v0)
    for r in out.values():
        assert abs(np.sum(r["F"] - M * G) * DT - M * (r["v"][-1] - V0)) < 1e-6 * M * G
    print("self-check passed")
