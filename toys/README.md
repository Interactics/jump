# Phase 1 toy problems

1. `cartpole_trapezoid.py` - cart-pole swing-up, trapezoidal collocation
2. `cartpole_jerk.py` - same, with jerk as the input
3. `two_phase_hop.py` - point mass: push-off phase + ballistic flight, free phase times
4. `three_step.py` - the T-ASE three-step idea on a planar 3-link leg, launch only: point mass + flywheel NLP -> least-squares guess -> whole-body NLP (from a held crouch vs from the guess)
5. `bouncing_ball.py` - bouncing ball as a hybrid system (mode, domain, flow, guard, reset): event-based simulation vs closed form, then a two-phase TO with the bounce as the phase link
