"""
verify.py — Trust Layer
--------------------------
This is the piece that makes the agent "grounded" instead of a normal
chatbot. Given a trained PINN and the physics parameters used, it decides
whether the solution should be trusted, flagged as uncertain, or rejected.

Two independent checks:
  1. PHYSICS RESIDUAL — does the solution obey the governing equation?
     (computed via pinn_solver.compute_residual)
  2. ANALYTICAL CROSS-CHECK — when a closed-form solution exists
     (underdamped case), how far off is the PINN from the exact math?

The agent uses this verdict to decide what to tell the user — including
being honest when it's NOT confident, which is the opposite of how a
plain LLM behaves (which usually sounds confident regardless of accuracy).
"""

import numpy as np
from pinn_solver import compute_residual, analytical_solution

# Thresholds tuned empirically for this problem's typical scale.
RESIDUAL_OK_THRESHOLD = 0.5
RESIDUAL_WARN_THRESHOLD = 2.0
RMSE_OK_THRESHOLD = 0.3


def verify_solution(model, mass, damping, stiffness, x0, v0, t_values, x_values) -> dict:
    residual = compute_residual(model, mass, damping, stiffness, t_max=max(t_values))

    analytical = analytical_solution(mass, damping, stiffness, x0, v0, t_values)
    rmse = None
    if analytical is not None:
        rmse = float(np.sqrt(np.mean((np.array(x_values) - np.array(analytical)) ** 2)))

    # Decide a confidence verdict
    if residual < RESIDUAL_OK_THRESHOLD and (rmse is None or rmse < RMSE_OK_THRESHOLD):
        verdict = "high_confidence"
    elif residual < RESIDUAL_WARN_THRESHOLD:
        verdict = "moderate_confidence"
    else:
        verdict = "low_confidence"

    return {
        "physics_residual": round(residual, 5),
        "rmse_vs_analytical": round(rmse, 5) if rmse is not None else None,
        "analytical_available": analytical is not None,
        "verdict": verdict,
    }
