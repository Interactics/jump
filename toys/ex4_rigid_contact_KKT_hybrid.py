import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 하이브리드 시스템 및 시나리오 설정
# ==========================================
m = 1.0            # 공의 질량 (kg)
g = 9.81           # 중력가속도 (m/s^2)
e = 0.7            # 반발 계수 (0: 비탄성 착지, 1: 완전 탄성 충돌)

z0 = 1.0           # 초기 높이 (m)
z_target = 1.2     # 최종 목표 최고점 높이 (m)

NUM_BOUNCES = 2    # 충돌 횟수 (1 -> 2-Phase, 2 -> 3-Phase)
NUM_PHASES = NUM_BOUNCES + 1
N_STEPS = 20       # 각 Phase당 이산화 격자(Node) 수

opti = ca.Opti()

# ==========================================
# 2. 결정 변수 (Decision Variables) 정의
# ==========================================
# 각 연속 구간(Phase)의 상태 및 지속 시간
z = [opti.variable(N_STEPS + 1) for _ in range(NUM_PHASES)]
v = [opti.variable(N_STEPS + 1) for _ in range(NUM_PHASES)]
T = [opti.variable() for _ in range(NUM_PHASES)]

# 각 충돌(Impact) 순간의 KKT 변수
v_post = [opti.variable() for _ in range(NUM_BOUNCES)]  # 충돌 직후 속도 (v+)
Lambda = [opti.variable() for _ in range(NUM_BOUNCES)]  # 지면 충격량 (Impulse)

# ==========================================
# 3. 목적 함수 (Objective Function)
# ==========================================
# 초기 발사 에너지(v0^2)와 총 비행 시간(sum T) 최소화
opti.minimize(v[0][0]**2 + 0.1 * sum(T))

# ==========================================
# 4. 제약조건 (Constraints)
# ==========================================
# (A) 각 구간(Phase) 내부의 연속 동역학 (사다리꼴 적분)
for i in range(NUM_PHASES):
    opti.subject_to(T[i] >= 0.05)  # 시간 역전 방지
    dt = T[i] / N_STEPS
    for k in range(N_STEPS):
        opti.subject_to(z[i][k+1] == z[i][k] + 0.5 * (v[i][k] + v[i][k+1]) * dt)
        opti.subject_to(v[i][k+1] == v[i][k] - g * dt)
        opti.subject_to(z[i][k] >= 0.0)  # 지면 관통 금지

# (B) 초기 및 최종 경계 조건
opti.subject_to(z[0][0] == z0)            # 시작 높이 (초기 속도 v[0][0]는 솔버가 찾음)
opti.subject_to(z[-1][-1] == z_target)    # 최종 목표 높이 도달
opti.subject_to(v[-1][-1] == 0.0)         # 최종 최고점에서 속도 = 0

# (C) 가드 조건(Guard) & KKT 충돌 리셋 맵(Reset Map)
for imp in range(NUM_BOUNCES):
    v_pre = v[imp][-1]  # 이전 구간의 마지막 노드 = 충돌 직전 (T_i^-)
    
    # 1) Guard 조건: 지면(z=0)에 하강 속도로 도달
    opti.subject_to(z[imp][-1] == 0.0)
    opti.subject_to(v_pre <= 0.0)
    
    # 2) KKT 충돌 방정식: [m, -1; 1, 0] * [v+; Lambda] = [m*v-; -e*v-]
    opti.subject_to(m * v_post[imp] - Lambda[imp] == m * v_pre)  # 운동량 보존
    opti.subject_to(v_post[imp] == -e * v_pre)                   # 반발 계수 법칙
    opti.subject_to(Lambda[imp] >= 0.0)                          # 일방향 충격량 제약
    
    # 3) 다음 구간의 첫 번째 노드 = 충돌 직후 (T_i^+) 연결
    opti.subject_to(z[imp+1][0] == 0.0)
    opti.subject_to(v[imp+1][0] == v_post[imp])

# ==========================================
# 5. 초기 추정값(Initial Guess) 및 솔버 실행
# ==========================================
for i in range(NUM_PHASES):
    opti.set_initial(T[i], 0.5)
opti.set_initial(v[0][0], -5.0 * NUM_BOUNCES)

opti.solver('ipopt')
sol = opti.solve()

# ==========================================
# 6. 결과 출력 및 그래프 시각화
# ==========================================
print("\n================ 최적화 결과 ================")
print(f"최적 초기 발사 속도 (v0): {sol.value(v[0][0]):.4f} m/s")
for i in range(NUM_PHASES):
    print(f"Phase {i+1} 소요 시간 (T{i+1}): {sol.value(T[i]):.4f} s")
for imp in range(NUM_BOUNCES):
    print(f"[충돌 {imp+1}] v-: {sol.value(v[imp][-1]):.3f} m/s -> "
          f"v+: {sol.value(v_post[imp]):.3f} m/s | 충격량 Λ: {sol.value(Lambda[imp]):.3f} N·s")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
t_offset = 0.0

for i in range(NUM_PHASES):
    t_arr = t_offset + np.linspace(0, sol.value(T[i]), N_STEPS + 1)
    z_arr = sol.value(z[i])
    v_arr = sol.value(v[i])
    
    ax1.plot(t_arr, z_arr, '-o', markersize=3, label=f'Phase {i+1}')
    ax2.plot(t_arr, v_arr, '-o', markersize=3, label=f'Phase {i+1}')
    
    if i < NUM_BOUNCES:
        t_imp = t_arr[-1]
        ax1.axvline(t_imp, color='r', linestyle='--', alpha=0.6)
        ax2.plot([t_imp, t_imp], [v_arr[-1], sol.value(v_post[i])],
                 'r--', linewidth=1.5, label='Reset Map Jump' if i == 0 else "")
    t_offset += sol.value(T[i])

ax1.set_ylabel('Height z (m)')
ax1.set_title(f'Hybrid OCP: Bouncing Ball ({NUM_BOUNCES} Bounces, e={e})')
ax1.grid(True)
ax1.legend()

ax2.axhline(0, color='k', linewidth=0.8)
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Velocity v (m/s)')
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()
