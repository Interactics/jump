# REQUIREMENTS — Forward Jump + Landing Trajectory Optimization (H1-2, 2D, Offline)

> Handoff document for implementation. Base paper: Qi et al., "A Three-Step Optimization Framework With Hybrid Models for a Humanoid Robot's Jump Motion," IEEE T-ASE 2025 (**[TASE]**). Landing controller reference: Qi et al., "Vertical Jump of a Humanoid Robot With CoP-Guided Angular Momentum Control and Impact Absorption," IEEE T-RO 2023 (**[TRO]**).
>
> Revised 2026-11-29 against the existing code base and its results (`CLAUDE.md`, Phases 0–6). Numbers in `#n` refer to the "Differences from the paper" table in `CLAUDE.md`.

---

## 1. Goal

Generate an offline, dynamically feasible trajectory for **one forward jump including landing**, starting and ending at rest in the **same crouch posture**, for Unitree H1-2 in the sagittal plane.

```
[rest, crouch] → Launch (stance) → Flight → Landing (stance) → [rest, crouch]
```

**Main difference from [TASE] and from the current pipeline:**
- The landing phase is part of the trajectory optimization. Today the plan ends at touch-down and the landing controller (`sim/landing.py`) takes over with a set-point.
- The symmetric landing-angle constraint ([TASE] Eq. 27) is removed. The landing angle, and with it the landing offset (foot ahead of the CoM), become decision variables. This replaces the hand-tuned `LAND_OFFSET = 0.09 m` (#22).

**This is an extension outside the paper.** It goes behind a flag (as the box extension does: `landing=True`). The default, paper-faithful pipeline (Stage 1 → 2 → 3, landing controller) must stay unchanged and keep passing the Phase 5 gate.

## 2. Scope

| In scope (v1) | Out of scope (later) |
|---|---|
| 2D sagittal plane, both legs symmetric | 3D jumps / other directions |
| Single forward jump, rest → rest (crouch → crouch) | Rebound (land-and-immediately-jump), periodic constraints |
| Offline optimization | Online / MPC |
| MuJoCo validation | Real hardware |
| Repeated jumps = replaying the same rest-to-rest trajectory | — |

Rest → rest is the stepping stone towards consecutive jumps. Replay only works if the end state equals the start state (Sec. 6.1, landing terminal).

## 3. Environment and existing code

- Workspace: `~/Desktop/KIT/26:27 Winter/5 consecutive jump/workspace/humanoid_jump`
- Python, conda env `mujoco_env` on this Mac (`mujoco` elsewhere): MuJoCo 3.9.0, CasADi 3.7.2, Pinocchio 4.0.0 (conda-forge).
- Optimization: CasADi Opti + IPOPT, own trapezoidal collocation (`collocation.py`), multi-phase in one NLP.
- Robot: `h1_2_handless` from `unitree_mujoco` (MJCF) and `unitree_ros` (URDF); verified identical in mass, CoM and CAM (Phase 0).
- **Extend the existing modules; do not start a parallel code base:**

| Needed | Already exists |
|---|---|
| SRMP model | `models/srmp.py` (Lagrangian, energy check) |
| Stage 1 launch + flight, one NLP | `stages/stage1_srmp.py` (`launch(h, l, joint=True)`) |
| 7-DOF symmetric whole-body model | `models/symmetric.py` (URDF + Pinocchio, planar root, left = right matrix) |
| Stage 2 QP guess | `stages/stage2_qp.py` |
| Stage 3 launch + flight, one NLP | `stages/stage3_nlp.py` (`solve(ref, hard_cam, guess)`) |
| MuJoCo execution + metrics | `sim/mujoco_runner.py` (`load`, `play`, `summarize`), `sim/landing.py` |

- Record **iterations and wall time** for every stage, as now.

## 4. Notation

Keep the names already used in the code. Meaning and signs:

| Meaning | [TASE] | Code |
|---|---|---|
| Leg angle (support point → CoM vs. vertical), + = CoM ahead of the foot | θ_l | `th_l` |
| Leg length (support point → CoM) | φ | `phi` |
| Barbell angle **relative to the leg** | θ_pl | `th_pl` |
| Trunk (barbell) absolute angle | θ_l + θ_pl | `th_l + th_pl` |
| Barbell radius | ϕ | `r` |
| Pitch inertia about the CoM | ρ | `rho = m * r**2` (two masses m/2) |
| Leg axial force / pivot torque | F_φ / τ_l | as in `srmp.py` |
| Take-off vertical velocity | v_z^exp | `vz = sqrt(2 g h)` |
| Centroidal angular momentum | L | `L` |

Signs: x forward, z up, pitch about +y (MuJoCo convention: positive = nose-down). Stage 1's backward rotation shows as L < 0 (about −6.5 for h 0.10, l 0.40).

## 5. Models

### 5.1 SRMP-2D (Stage 1)
- As implemented: massless leg, two point masses m/2 at ±r, support point fixed during stance. Support point = ankle projected on the floor (`scripts/srmp_numbers.py`).
- Inertia: `rho = m * r**2`. The measured range 6.1–13.6 kg·m² already contains the links' own inertia, so `rho_I = 0` (#8). **Do not add a separate `I_int` on top**; if it is introduced, the bounds on r must be re-derived so the total stays in the measured range.
- Landing stance uses the same model with the support point at the touch-down foot position (a decision variable).

### 5.2 Whole-body sagittal model (Stage 3)
- Use `models/symmetric.py` as is: full URDF in Pinocchio, planar root (x, z, pitch), joints hip pitch, knee, ankle pitch, shoulder pitch per side, left = right through a selection matrix. Verified against MuJoCo (CoM 1e-8 m, CAM 1.5e-6). No hand-merged link parameters (#10).
- Limits (L+R sums): hip 400, knee 600, ankle 120, shoulder 80 N·m; ranges as in `CLAUDE.md`.

### 5.3 Stage 2 QP (warm start)
- Exists; measured in Phase 4: ×1.8 median on Stage 3 time, no gain in success rate. Keep it as the default guess for launch + flight. A landing QP is optional (Sec. 6.2).

### 5.4 Foot contact
- Stance phases use the **whole sole fixed and flat**, CoP inside the sole (#12), in launch and in landing. A point toe contact cannot transmit the ankle torque.
- Touch-down is **flat-foot** (toe and heel together): one contact mode. Toe-first then heel adds a phase; leave it for later.

## 6. Optimization formulation

### 6.1 Stage 1 — SRMP, three phases in one NLP

**Launch** — as implemented in `stage1_srmp.launch(joint=True)`:
- States: positions, velocities, accelerations of `[th_l, phi, th_pl, r]`; controls: jerks.
- Costs and weights: Table I, except **W_t = 5e7** (#7). Launch duration free; `t_max` only a safeguard.
- CoP constraint in the multiplied form with Fz ≥ 0 (#5).
- Take-off: `vz = sqrt(2 g h)`, F_φ = 0 and τ_l = 0 (two constraints), L̇ = 0.

**Flight** ([TASE] Sec. IV-B, modified):
- States `th_l, r` and derivatives; control: jerk of r. ω = L / rho, L constant = launch terminal L (explicit link, #6).
- Duration from ballistic CoM motion between take-off and touch-down CoM heights (touch-down height follows from the landing posture). Not `2 vz / g`.
- **Eq. 27 removed.** Touch-down `th_l` free, bounded by leg reach (phi 0.60–0.93 m).
- Expected effect: L is no longer forced to about −6.5 by the mirrored landing (CLAUDE.md, Stage 1 lessons). Report the L the solver picks.

**Landing** (new):
- Same state/control structure as launch; support point at the touch-down foot x (decision variable).
- Touch-down link: CoM position and velocity, L, rho continuous. The SRMP has massless legs, so **there is no impact at this level**: Stage 1 landing forces are optimistic compared with the real robot (MuJoCo now shows 6.4 BW at impact). State this when comparing.
- Constraints: friction (μ 0.7), CoP inside the sole (multiplied form), Fz ≥ 0, upper bound on Fz as a proxy for joint torque limits (ankle 120 N·m is the weak point), leg length bounds.
- Cost: GRF rate (available directly, since jerk is the control), trunk angle deviation, jerk. Peak GRF and torque proxies as alternatives (Open question 3).
- Terminal: **the initial crouch state**: same `th_l, phi, th_pl, r` as the start, all velocities and accelerations zero, L = 0. Only then can the trajectory be replayed (Sec. 2).
- Landing duration: free, with bounds. **Do not bound it tightly.** Stopping requires the capture point x_c + v_x·√(z/g) to be inside the sole. With v_x ≈ 0.54 m/s and z ≈ 0.8 m it lies about 0.15 m ahead of the CoM, so the solver must choose the foot placement and touch-down angle together. The current landing controller needs more than 2 s to settle in x.

### 6.2 Stage 2 — QP guess
- Launch and flight: existing `stage2_qp.py`.
- Landing: first use a simple guess (blend from the planned touch-down posture to the crouch). A landing QP only if Stage 3 does not converge from it.

### 6.3 Stage 3 — Whole body, three phases
- Launch and flight as in `stage3_nlp.py`: hard CAM (Eq. 47), soft tracking of CoM velocity and rho, flat foot, torque/friction/CoP limits.
- Replace the landing-foot constraint (foot at x = l, offset `LAND_OFFSET`) by: sole flat on the floor at touch-down, foot x matching the Stage 1 touch-down (soft), l as the target distance.
- **Touch-down model A — rigid plastic impact map** (first):
  - Δq̇ = −M⁻¹Jᵀ(J M⁻¹ Jᵀ)⁻¹ J q̇⁻, with J the sole contact Jacobian (both corners, flat foot).
  - Impulse constraints: Λ_z ≥ 0 and |Λ_x| ≤ μ Λ_z at each corner.
  - Phase link: q continuous, q̇ jumps by Δq̇, q̈ free at the start of landing (state is [q, q̇, q̈], control is jerk).
  - Add a small cost on the sole velocity just before touch-down. It lets the solver retract the leg and reduce the impact loss.
  - Expect a mismatch with MuJoCo's soft contact; measure it.
- Keep an interface for **B — short stiff contact phase** later.
- Landing: stance with the sole fixed and flat, wrench as variables (in body weights, as now), friction, CoP, torque limits; terminal = initial crouch at rest.

**Convergence risk.** Stage 3 today converges on 16/20 targets and is sensitive to the landing offset (358–1442 iters); the cause is conditioning (Phase 4). The landing phase adds about 50 % more variables. Build it in two steps:
1. **Landing-only NLP**, starting from the touch-down state of the existing solution (`results/stage3_nlp.npz`, after the impact map). Gate: converges to the crouch within limits.
2. Then launch + flight + landing in one NLP.

Variable scaling stays off unless asked (it is outside the paper; CLAUDE.md "How to work with me").

## 7. Default task parameters

| Parameter | Default | Note |
|---|---|---|
| Jump distance `l` | 0.40 m | as in Phases 3–6 |
| Apex height `h` (CoM rise) | 0.10 m | the target every result so far uses; 0.15 after M2 |
| Friction μ | 0.7 | |
| Nodes | launch 40, flight 30 (as now), landing 30–40 | |
| Ground height at landing | same as take-off | box extension later |

## 8. Validation

1. **Execution:** joint PD + planned torque feedforward (#21), not position-only playback (overshoots take-off vz by 28 %).
2. **Switch to the landing trajectory when contact is detected** (vertical sole force > 80 N, as `TD_FORCE`), not at the planned time. Touch-down today is 3 ms off, with the CoM 1.1 cm and the foot 2.5 cm short of the plan.
3. **Landing execution variants:** (a) planned landing played back with PD + feedforward; (b) the existing landing controller with the planned landing as its reference. Report both.
4. **Metrics:** success criterion of Phase 6 (pelvis z > 0.6, |pitch| < 0.3, mean CoM speed over the last 0.5 s < 0.05, |CoM x − ankle x| < 0.1, touch-down within 10 cm of l), achieved distance and apex, impact peak Fz, peak joint torques, CoM/L/rho reference vs. actual (as in `results/com_ref_actual_h0.1_l0.4.png`), solve time per stage.

## 9. Milestones and acceptance criteria

| ID | Task | Done when |
|---|---|---|
| M0 | Reproduce [TASE] launch + flight on H1-2 2D | **Done** (Phases 0–6): 12.3 s pipeline, end to end 14/20 |
| M1 | Stage 1 with landing phase, Eq. 27 removed | Converges to the crouch at rest; report touch-down angle, landing offset and L vs. the symmetric case |
| M2a | Stage 3 landing-only NLP with impact map A | Converges from the existing touch-down state, within all limits |
| M2b | Stage 3 three phases | Full joint trajectory crouch → crouch within all limits; iterations, time, success on the Phase 6 grid |
| M3 | MuJoCo execution | Lands and settles without falling for the default task (Sec. 8 criterion) |
| M4 | Experiment | Table + plots, three cases: (1) current pipeline (symmetric landing, offset 0.09, landing controller), (2) symmetric landing forced inside the new TO, (3) optimized landing |

## 10. Deliverables

- Code in the existing modules, behind `landing=True` (Stage 1, Stage 3, runner). Each stage saves npz for the next one, as now.
- Self-checks (assert-based, like the existing ones): flight momentum conservation, impact map (post-impact sole velocity = 0, impulse inside the friction cone), terminal state = initial state.
- `CLAUDE.md`: new rows in the differences table for every change, results with iterations and wall time.

## 11. Known pitfalls in [TASE] (already handled in the code)

- φ (leg length) vs ϕ (barbell radius) are different variables.
- "F_l" in Eq. 18 is F_φ; "F = τ = 0" means two constraints.
- "Posture" means `th_pl` in Eq. 15 but the absolute trunk angle in Eq. 20.
- No L link between launch and flight is written; the sequential solve is infeasible (#6).
- Flight time `2 vz / g` assumes equal take-off and landing heights.
- Eq. 22's CoP fraction is 0/0 at take-off (#5).
- W_t = 5e5 leaves the launch time undetermined (#7).
- Eqs. 17 and 56 disagree on the landing posture (#16).
- Table IV flight weights do not converge on H1-2 (#17).
- No sign conventions given; ours are in Sec. 4.

## 12. Open questions (flag to the user, do not decide silently)

1. Touch-down model: is impact map A acceptable after the first results, or is B needed?
2. Terminal state: crouch at rest (replayable, default here) or standing (needs a transition)?
3. Landing cost: GRF rate (default) vs. peak GRF vs. torque proxy.
4. `I_int`: keep `rho_I = 0` (current) or split the measured inertia into `I_rel + I_int`?
5. Landing execution in MuJoCo: planned playback, landing controller tracking the plan, or both (default: both)?
