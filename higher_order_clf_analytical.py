"""
True Dubins car (constant speed) CLF-CBF-QP in 2D.

State:  x = [px, py, theta]
Dyn:    px_dot = v0*cos(theta)
        py_dot = v0*sin(theta)
        theta_dot = omega        (control)

Control: u = omega only

Relative-degree-2 CLF (goal):
  V = 0.5 * ||p - p_goal||^2
  V_dot  = v0 * s_g
  V_ddot = v0^2 + v0 * q_g * omega
  where
    dxg = px - gx, dyg = py - gy
    s_g = dxg*cos(theta) + dyg*sin(theta)         (forward component)
    q_g = -dxg*sin(theta) + dyg*cos(theta)        (lateral component)

  Condition (2nd order CLF):
    V_ddot <= -c1 * V_dot - c0 * V + delta,  delta >= 0

Relative-degree-2 CBF (circular obstacles):
  h = ||p - c||^2 - R^2
  h_dot  = 2*v0*s_o
  h_ddot = 2*v0^2 + 2*v0*q_o*omega
  where
    dx = px - cx, dy = py - cy
    s_o = dx*cos(theta) + dy*sin(theta)
    q_o = -dx*sin(theta) + dy*cos(theta)

  Exponential CBF (ECBF):
    h_ddot + 2*alpha*h_dot + alpha^2*h >= 0

QP decision vars: omega, delta
Objective: track omega_nom + penalize delta
"""

import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt


def wrap_to_pi(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def dubins_step(x: np.ndarray, omega: float, v0: float, dt: float) -> np.ndarray:
    px, py, th = x
    px2 = px + dt * v0 * np.cos(th)
    py2 = py + dt * v0 * np.sin(th)
    th2 = wrap_to_pi(th + dt * omega)
    return np.array([px2, py2, th2], dtype=float)


def clf_cbf_qp_omega(
    x: np.ndarray,
    goal: np.ndarray,
    obstacles: list,
    params: dict,
) -> tuple[float, dict]:
    """
    obstacles: list of dicts {"center": np.array([x,y]), "R": float}
    returns: omega, info
    """
    px, py, th = x
    gx, gy = goal
    v0 = params["v0"]

    # Nominal omega: steer to face goal direction
    alpha_heading = wrap_to_pi(np.arctan2(gy - py, gx - px) - th)
    omega_nom = float(np.clip(params["k_w"] * alpha_heading, -params["w_max"], params["w_max"]))

    # Decision vars
    omega = cp.Variable()
    delta = cp.Variable(nonneg=True)

    # Objective
    obj = params["w_w"] * cp.square(omega - omega_nom) + params["w_delta"] * cp.square(delta)

    cons = []
    cons += [omega >= -params["w_max"], omega <= params["w_max"]]

    # ---- CLF (relative degree 2) toward goal ----
    dxg, dyg = px - gx, py - gy
    V = 0.5 * (dxg * dxg + dyg * dyg)

    s_g = dxg * np.cos(th) + dyg * np.sin(th)
    q_g = -dxg * np.sin(th) + dyg * np.cos(th)

    Vdot = v0 * s_g
    Vddot = (v0 * v0) + (v0 * q_g) * omega  # affine in omega

    cons += [Vddot <= -params["clf_c1"] * Vdot - params["clf_c0"] * V + delta]

    # ---- CBFs (relative degree 2 ECBF) for obstacles ----
    for obs in obstacles:
        cx, cy = obs["center"]
        R = obs["R"] + params["cbf_margin"]

        dx, dy = px - cx, py - cy
        h = dx * dx + dy * dy - R * R

        s_o = dx * np.cos(th) + dy * np.sin(th)
        q_o = -dx * np.sin(th) + dy * np.cos(th)

        hdot = 2.0 * v0 * s_o
        hddot = 2.0 * v0 * v0 + 2.0 * v0 * q_o * omega  # affine in omega

        a = params["cbf_alpha"]
        cons += [hddot + 2.0 * a * hdot + (a * a) * h >= 0]

    prob = cp.Problem(cp.Minimize(obj), cons)

    try:
        prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
    except Exception:
        prob.solve(solver=cp.ECOS, warm_start=True, verbose=False)

    info = {
        "status": prob.status,
        "omega_nom": omega_nom,
        "alpha_heading": float(alpha_heading),
        "V": float(V),
        "delta": None if delta.value is None else float(delta.value),
    }

    if omega.value is None:
        info["fallback"] = True
        return omega_nom, info

    info["fallback"] = False
    return float(omega.value), info


def simulate():
    # ----- Scenario -----
    x0 = np.array([5.2, 6.0, 0.0], dtype=float)
    goal = np.array([6.0, 3.0], dtype=float)

    obstacles = [
        {"center": np.array([3.0, 2.0]), "R": 0.9},
        {"center": np.array([5.3, 4.2]), "R": 1.1},
        {"center": np.array([6.2, 1.6]), "R": 1.0},
    ]

    params = dict(
        # Dubins speed + omega bounds
        v0=1.0,
        w_max=2.5,
        # nominal steering gain
        k_w=2.0,
        # CLF gains (2nd order)
        clf_c0=1.5,
        clf_c1=2.0,
        # CBF ECBF gain
        cbf_alpha=2.0,
        cbf_margin=0.15,
        # QP weights
        w_w=1.0,
        w_delta=200.0,
    )

    dt = 0.05
    T = 25.0
    N = int(T / dt)

    xs = np.zeros((N + 1, 3), dtype=float)
    omegas = np.zeros(N, dtype=float)
    deltas = np.zeros(N, dtype=float)
    xs[0] = x0

    for k in range(N):
        omega, info = clf_cbf_qp_omega(xs[k], goal, obstacles, params)
        omegas[k] = omega
        deltas[k] = 0.0 if info["delta"] is None else info["delta"]
        xs[k + 1] = dubins_step(xs[k], omega, params["v0"], dt)

        # stop if close
        if np.hypot(xs[k + 1, 0] - goal[0], xs[k + 1, 1] - goal[1]) < 0.15:
            xs = xs[: k + 2]
            omegas = omegas[: k + 1]
            deltas = deltas[: k + 1]
            break

    # ----- Plots -----
    fig, ax = plt.subplots()
    ax.plot(xs[:, 0], xs[:, 1], label="trajectory")
    ax.scatter([x0[0]], [x0[1]], label="start")
    ax.scatter([goal[0]], [goal[1]], marker="*", s=140, label="goal")

    th = np.linspace(0, 2 * np.pi, 240)
    for obs in obstacles:
        c = obs["center"]
        R = obs["R"] + params["cbf_margin"]
        ax.plot(c[0] + R * np.cos(th), c[1] + R * np.sin(th), linewidth=2)

    ax.set_aspect("equal", "box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.set_title("Dubins (v const) CLF-CBF-QP Navigation")
    plt.show()

    fig2, ax2 = plt.subplots()
    t = np.arange(len(omegas)) * dt
    ax2.plot(t, omegas, label="omega")
    ax2.plot(t, deltas, label="delta (CLF relax)")
    ax2.set_xlabel("time [s]")
    ax2.legend()
    ax2.set_title("Control + CLF Relaxation")
    plt.show()


if __name__ == "__main__":
    simulate()
