# Phase 1 toy problems

1. `cartpole_trapezoid.py` - cart-pole swing-up, trapezoidal collocation
2. `cartpole_jerk.py` - same, with jerk as the input
3. `two_phase_hop.py` - point mass: push-off phase + ballistic flight, free phase times
4. `three_step.py` - the T-ASE three-step idea on a planar 3-link leg, launch only: point mass + flywheel NLP -> least-squares guess -> whole-body NLP (from a held crouch vs from the guess)
5. `bouncing_ball.py` - bouncing ball as a hybrid system (mode, domain, flow, guard, reset): event-based simulation vs closed form, then a two-phase TO with the bounce as the phase link
6. `ex1_ball_to.py` - EXERCISE (to fill in): the bouncing-ball TO with TODO 1-9 and a grader (`python toys/ex1_ball_to.py`). Solution: `bouncing_ball.py` Part 2
7. `compliance_landing.py` - compliance (impedance) control of a landing, CoM height only, H1-2 numbers: stiffness sweep at critical damping (stroke vs peak force, bottoming out) + the real landing-controller gains
8. `ex2_compliance.py` - EXERCISE (to fill in): impedance landing, TODO 1-5 (force law, simulation, metrics, peak-force formula, feasible stiffness band) with a grader against closed forms (`python toys/ex2_compliance.py`). Solution: mostly `compliance_landing.py`
9. `sliding_mode.py` - sliding mode control on a double integrator with an unknown bounded disturbance: SMC (sign) vs QSM (boundary layer); checks the reaching-time bound, exp(-c t) decay on the surface, the QSM band
10. `ex3_sliding_mode.py` - EXERCISE (to fill in): SMC, TODO 1-4 (surface, equivalent control, sign, smooth sign) with a grader against closed forms (`python toys/ex3_sliding_mode.py`). Solution: `sliding_mode.py`
