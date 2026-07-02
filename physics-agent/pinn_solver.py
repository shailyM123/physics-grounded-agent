"""
pinn_solver.py — Physics-Informed Neural Network for a Damped Oscillator
--------------------------------------------------------------------------
THE PHYSICS PROBLEM:
A mass-spring-damper system: m*x''(t) + c*x'(t) + k*x(t) = 0
    x(0) = x0   (starting position)
    x'(0) = v0  (starting velocity)

This is the same equation behind: car suspensions, building sway during
earthquakes, vibrating machinery, a swinging pendulum with friction.

THE KEY IDEA (this is what makes it a "PINN" and not just a normal neural
network): instead of training the network only on example data points, we
also train it to obey the DIFFERENTIAL EQUATION ITSELF. We use
autograd (torch.autograd.grad) to compute the network's own derivatives
x'(t) and x''(t), plug them into the physics equation, and penalize the
network whenever the equation isn't satisfied. This means the model learns
physically consistent behavior, not just pattern-matched curve fitting.

WHY THIS MATTERS FOR THE "AGENT" PART:
Because we know the governing equation, we can later independently CHECK
any prediction by plugging it back into the equation and seeing how close
the "residual" (left-hand side minus zero) is to zero. That check is what
lets our AI agent verify its own answers instead of blindly trusting them —
this is the core of the whole project.
"""

import torch
import torch.nn as nn
import numpy as np


class PINN(nn.Module):
    """A small feed-forward network: takes time t, outputs position x(t)."""

    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, t):
        return self.net(t)


def train_pinn(mass: float, damping: float, stiffness: float,
                x0: float, v0: float, t_max: float,
                epochs: int = 3000, lr: float = 1e-3) -> PINN:
    """
    Trains a fresh PINN for ONE specific set of physics parameters.
    (In a real production system you'd train one general model that takes
    m, c, k as extra inputs so you don't retrain every time — noted in the
    'next steps' section of the README. Retraining per-query keeps this
    version simple enough to understand end-to-end.)
    """
    model = PINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Collocation points: random times inside [0, t_max] where we ENFORCE
    # the physics equation must hold.
    t_physics = torch.linspace(0, t_max, 200).view(-1, 1)
    t_physics.requires_grad = True

    # Initial condition point: t = 0
    t0 = torch.tensor([[0.0]], requires_grad=True)

    for epoch in range(epochs):
        optimizer.zero_grad()

        # ---- 1. Physics loss: does the network obey m*x'' + c*x' + k*x = 0 ? ----
        x = model(t_physics)
        dx_dt = torch.autograd.grad(x, t_physics, torch.ones_like(x),
                                     create_graph=True)[0]
        d2x_dt2 = torch.autograd.grad(dx_dt, t_physics, torch.ones_like(dx_dt),
                                       create_graph=True)[0]
        residual = mass * d2x_dt2 + damping * dx_dt + stiffness * x
        physics_loss = torch.mean(residual ** 2)

        # ---- 2. Initial condition losses: x(0) = x0, x'(0) = v0 ----
        x_at_0 = model(t0)
        dx_dt_at_0 = torch.autograd.grad(x_at_0, t0, torch.ones_like(x_at_0),
                                          create_graph=True)[0]
        ic_position_loss = (x_at_0 - x0) ** 2
        ic_velocity_loss = (dx_dt_at_0 - v0) ** 2

        loss = physics_loss + 10 * (ic_position_loss + ic_velocity_loss).mean()
        loss.backward()
        optimizer.step()

    return model


def predict(model: PINN, t_max: float, n_points: int = 100):
    """Returns (t_values, x_values) as plain python lists for JSON output."""
    t = torch.linspace(0, t_max, n_points).view(-1, 1)
    with torch.no_grad():
        x = model(t)
    return t.squeeze().tolist(), x.squeeze().tolist()


def compute_residual(model: PINN, mass: float, damping: float, stiffness: float,
                      t_max: float, n_points: int = 50) -> float:
    """
    THE VERIFICATION STEP.
    Plugs the trained model's own predictions back into the governing
    equation. If the model learned correctly, this should be close to 0.
    This is what the agent checks before trusting its own tool output —
    the "self-verification" that separates this from a normal chatbot.
    """
    t = torch.linspace(0.01, t_max, n_points).view(-1, 1)
    t.requires_grad = True
    x = model(t)
    dx_dt = torch.autograd.grad(x, t, torch.ones_like(x), create_graph=True)[0]
    d2x_dt2 = torch.autograd.grad(dx_dt, t, torch.ones_like(dx_dt), create_graph=True)[0]
    residual = mass * d2x_dt2 + damping * dx_dt + stiffness * x
    return float(torch.mean(residual ** 2).item())


def analytical_solution(mass: float, damping: float, stiffness: float,
                         x0: float, v0: float, t_values):
    """
    Closed-form solution for the UNDERDAMPED case (most common case:
    damping is small relative to mass/stiffness). Used as a ground-truth
    cross-check for evaluation — comparing PINN predictions against real
    math, not just against itself.
    Underdamped condition: c^2 < 4*m*k
    """
    t_values = np.array(t_values)
    discriminant = damping ** 2 - 4 * mass * stiffness
    if discriminant >= 0:
        return None  # not underdamped; skip analytical comparison

    omega0 = np.sqrt(stiffness / mass)
    zeta = damping / (2 * np.sqrt(mass * stiffness))
    omega_d = omega0 * np.sqrt(1 - zeta ** 2)

    A = x0
    B = (v0 + zeta * omega0 * x0) / omega_d
    x_t = np.exp(-zeta * omega0 * t_values) * (A * np.cos(omega_d * t_values) + B * np.sin(omega_d * t_values))
    return x_t.tolist()
