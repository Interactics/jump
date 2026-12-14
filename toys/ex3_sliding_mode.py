"""Exercise 3: sliding mode control (SMC) and its smooth version (QSM).

Task: x'' = u + d(t) 를 r(t) = 0.5 sin t 에 추종시킵니다. d(t)는 제어기가 모르는 외란이고 |d| <= D = 1 입니다.
1 m 떨어진 곳에서 출발합니다.

| SMC 구성 요소              | 코드                                     |
|---------------------------|------------------------------------------|
| 미끄럼면 lam = e' + c e     | TODO 1 surface()                          |
| 등가 제어 (d = 0이면 lam' = 0) | TODO 2 u_eq()                            |
| 도달 조건 lam' = -eps sign  | TODO 3 switch(..., "smc")                 |
| 경계층 (QSM)               | TODO 4 switch(..., "qsm")                 |
| 외란 한계 eps > D           | 상수 EPS, D (TODO 아님, PREDICT 4에서 생각) |

How to work:
  0. 먼저 PREDICT를 손으로 채웁니다 (모르면 None).
  1. TODO를 1부터 순서대로 채우고, 하나 채울 때마다 실행합니다: python toys/ex3_sliding_mode.py
  2. 채점기는 TODO마다 따로 검사하고, 마지막에 시뮬레이션 결과를 손 계산 값(닫힌 해, 한계식)과 비교합니다.
모든 검사를 통과하기 전에는 toys/sliding_mode.py (정답)를 열지 마세요.
"""
import numpy as np

C, EPS, D, DELTA = 5.0, 2.0, 1.0, 0.05
A, W, DT, T = 0.5, 1.0, 1e-3, 6.0
X0 = (1.0, 0.0)

PREDICT = {
    "reach time [s] (손 계산 상한 |lam0| / (eps - D) 와 비교해 짧을까 길까, 그리고 왜)": None,
    "SMC 입력 u의 부호가 6 s 동안 바뀌는 횟수 (대략 자릿수: 10? 100? 1000?)": None,
    "4 s 이후 추종 오차 |e|: SMC와 QSM 중 어느 쪽이 더 클까": None,
    "EPS = 0.5 (< D) 로 바꾸면 어떻게 될까": None,
}


def ref(t):
    return A * np.sin(W * t), A * W * np.cos(W * t), -A * W**2 * np.sin(W * t)


def dist(t):
    return D * np.sin(7 * t)


# ---------------------------------------------------------------- TODO 1
def surface(e, ed):
    # lam = 0 이면 e(t) = e0 exp(-C t) 가 되도록 e, ed, C 로 lam 을 만드세요. 한 줄.
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------- TODO 2
def u_eq(e, ed, rdd):
    # 외란이 없을 때(d = 0) lam' = 0 을 만드는 입력.
    # lam' = e'' + C e',  e'' = x'' - r'' = u - rdd  를 이용해 u 에 대해 푸세요. 한 줄.
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------- TODO 3, 4
def switch(lam, kind):
    # kind == "smc": 불연속 부호 함수 (np.sign)
    # kind == "qsm": 0 근처 폭 DELTA 안에서 선형이 되는 부드러운 부호 함수 (논문 T-RO Eq. 2)
    raise NotImplementedError("TODO 3 / TODO 4")


# ---------------------------------------------------------------- given, no need to edit
def control(t, x, xd, kind):
    r, rd, rdd = ref(t)
    e, ed = x - r, xd - rd
    lam = surface(e, ed)
    return u_eq(e, ed, rdd) - EPS * switch(lam, kind), e, lam


def simulate(kind, eps=None):
    global EPS
    eps0, EPS = EPS, (EPS if eps is None else eps)
    try:
        x, xd = X0
        log = []
        for k in range(int(T / DT)):
            t = k * DT
            u, e, lam = control(t, x, xd, kind)
            xd += (u + dist(t)) * DT
            x += xd * DT
            log.append((t, e, lam, u))
        return np.array(log)
    finally:
        EPS = eps0


def check_parts():
    ok = True

    def report(name, cond, info):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name:28s} {info}")
        ok &= bool(cond)

    lam = surface(1.0, -0.5)
    report("TODO 1 surface", np.isclose(lam, 4.5), f"surface(e=1, ed=-0.5) = {lam}, expected 4.5 (C = 5)")
    e, ed, rdd = 0.3, -0.2, 0.7
    u = u_eq(e, ed, rdd)
    lamdot = (u - rdd) + C * ed                      # lam' with d = 0
    report("TODO 2 u_eq", np.isclose(lamdot, 0.0), f"u_eq(0.3, -0.2, 0.7) = {u}  ->  lam' = {lamdot}, expected 0")
    s = [switch(v, "smc") for v in (-0.3, 1e-4, 2.0)]
    report("TODO 3 switch smc", np.allclose(s, [-1, 1, 1]), f"switch(-0.3, 1e-4, 2.0) = {s}, expected [-1, 1, 1]")
    q = [switch(v, "qsm") for v in (0.0, DELTA, -9.0)]
    exp = [0.0, 0.5, -9.0 / (9.0 + DELTA)]
    report("TODO 4 switch qsm", np.allclose(q, exp), f"switch(0, DELTA, -9) = {np.round(q, 4)}, expected {np.round(exp, 4)}")
    return ok


def check():
    if not check_parts():
        print("\n먼저 실패한 TODO를 고치세요 (위에서 첫 번째 FAIL).")
        return
    lam0 = surface(X0[0] - ref(0)[0], X0[1] - ref(0)[1])
    bound = abs(lam0) / (EPS - D)                     # independent: reaching-time bound
    band = DELTA * D / (EPS - D)                      # independent: QSM boundary-layer band of lam
    res = {}
    for kind in ("smc", "qsm"):
        t, e, lam, u = simulate(kind).T
        hit = np.argmax(np.abs(lam) < 0.02)
        tail = t > 4.0
        res[kind] = dict(reach=t[hit], e=np.abs(e[tail]).max(), lam=np.abs(lam[tail]).max(),
                         flips=int(np.sum(np.diff(np.sign(u)) != 0)), t=t, e_all=e, lam_all=lam)
    s, q = res["smc"], res["qsm"]
    k0 = np.argmax(np.abs(s["lam_all"]) < 0.02); k1 = k0 + int(0.4 / DT)
    ratio, exact = s["e_all"][k1] / s["e_all"][k0], np.exp(-C * 0.4)
    t, e, lam, u = simulate("smc", eps=0.5).T
    weak = np.abs(lam[t > 4.0]).max()

    print()
    for name, cond, info in (
        ("reaching time <= bound", s["reach"] <= bound + 0.01, f"SMC {s['reach']:.3f} s, QSM {q['reach']:.3f} s, bound |lam0|/(eps-D) = {bound:.3f} s"),
        ("on surface: e ~ exp(-c t)", abs(ratio - exact) < 0.02, f"e(t+0.4)/e(t) = {ratio:.4f}, exp(-0.4 C) = {exact:.4f}"),
        ("QSM stays in its band", q["lam"] <= 1.1 * band, f"max|lam| after 4 s = {q['lam']:.4f}, band delta D/(eps-D) = {band:.4f}"),
        ("SMC chatters, QSM not", s["flips"] > 50 * max(q["flips"], 1), f"sign flips of u: SMC {s['flips']}, QSM {q['flips']}"),
    ):
        print(f"[{'PASS' if cond else 'FAIL'}] {name:28s} {info}")
    print(f"\n4 s 이후 max|e|: SMC {s['e']:.2e}, QSM {q['e']:.2e}")
    print(f"EPS = 0.5 (< D): 4 s 이후 max|lam| = {weak:.3f} (EPS = 2 에서는 SMC {s['lam']:.4f})")
    print("\nPREDICT:")
    for k, v in PREDICT.items():
        print(f"  {k}: {v}")
    print("결과와 예측을 비교해 보세요. 어긋난 곳이 공부할 곳입니다.")


if __name__ == "__main__":
    check()
