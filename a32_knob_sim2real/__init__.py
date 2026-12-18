"""Sim-to-Real hardware-deployable single-knob screwing package for A3.2 left hand (tsensei_v3_2_20d_1204).

Key design guarantees:
  - 100% fixed wrist (nu == 20 hand actuators only; ZERO wrist joints/actuators during screwing).
  - 100% pure-proprioception deployable Actor (197D history of q, qd, q_err, prev_act, gait_phase; ZERO privileged obs).
  - Asymmetric Actor-Critic PPO during training (Critic sees privileged sim forces & DR params; exported Actor is pure NumPy/ONNX).
  - Strict <= 4.0 N hardware-safe per-finger contact force budget & 0.00 N board collision.
  - Full Sim-to-Real domain randomization (XY/Z/tilt/yaw mount error, friction, thread resistance, PD/effort/slew, latency, encoder noise).
"""
