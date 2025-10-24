# import numpy as np
# import matplotlib.pyplot as plt
# from cbfs import vanilla_cbf_circle as cbf
# from cbfs import vanilla_clf as clf

# # --- Grid of state points ---
# x_vals = np.linspace(-3, 3, 50)
# y_vals = np.linspace(-3, 3, 50)
# X, Y = np.meshgrid(x_vals, y_vals)

# # --- Parameters ---
# goal1 = np.array([0.0, 2.0])
# goal2 = np.array([-2.0, 2.0])
# obstacle = np.array([0.0, 1.6])
# safe_radius = 0.1

# # --- Compute surface ---
# Z = np.zeros_like(X)
# for i in range(X.shape[0]):
#     for j in range(X.shape[1]):
#         x_state = np.array([X[i, j], Y[i, j]])
#         V1 = clf(x_state, goal1)
#         V2 = clf(x_state, goal2)
#         H = cbf(x_state, obstacle, safe_radius)
#         Z[i, j] = V1 + V2 - H   # Favor goals, penalize unsafe region

# # --- Compute true surface height for markers ---
# def total_potential(x):
#     V1 = clf(x, goal1)
#     V2 = clf(x, goal2)
#     H = cbf(x, obstacle, safe_radius)
#     return V1 + V2 - H

# z_goal1 = total_potential(goal1)
# z_goal2 = total_potential(goal2)
# z_obst  = total_potential(obstacle)

# # --- 3D plot ---
# fig = plt.figure(figsize=(9, 6))
# ax = fig.add_subplot(111, projection="3d")
# surf = ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none", alpha=0.9, zorder=0)

# # --- Add goals and obstacle on the actual surface ---
# ax.scatter(goal1[0], goal1[1], z_goal1, s=120, c="blue", label="Goal 1", depthshade=True, zorder=10)
# ax.scatter(goal2[0], goal2[1], z_goal2, s=120, c="green", label="Goal 2", depthshade=True, zorder=10)
# ax.scatter(obstacle[0], obstacle[1], z_obst, s=160, c="red", marker="o", label="Obstacle", depthshade=True, zorder=10)

# # Optional: safety circle (flat in XY plane)
# theta = np.linspace(0, 2*np.pi, 100)
# ox = obstacle[0] + safe_radius * np.cos(theta)
# oy = obstacle[1] + safe_radius * np.sin(theta)
# oz = np.full_like(ox, z_obst)
# ax.plot(ox, oy, oz, "r--", linewidth=1.2)

# # --- Labels ---
# ax.set_xlabel("x")
# ax.set_ylabel("y")
# ax.set_zlabel(r"$V_1 + V_2 - h$")
# ax.set_title("Combined Potential Surface (Markers on Surface)")
# fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label="Potential value")
# ax.legend()
# plt.tight_layout()
# plt.show()

import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
from tqdm import tqdm
from cbfs import vanilla_cbf_circle as cbf
from cbfs import vanilla_clf as clf
from dynamics import SimpleDynamics

# --- Simulation / system setup ---
goal1 = np.array([0.0, 2.0])
goal2 = np.array([-2.0, 2.0])
obstacle = np.array([0.0, 1.6])
safe_radius = 0.1

gamma, alpha = 10.0, 1.0
lambda_delta = 10.0
u_max = 1.0
dynamics = SimpleDynamics()

# --- Grid ---
x_vals = np.linspace(-3, 3, 100)
y_vals = np.linspace(-2, 3, 100)
X, Y = np.meshgrid(x_vals, y_vals)
Z_qp = np.zeros_like(X)

# --- Evaluate QP cost J*(x) over grid ---
for i in tqdm(range(X.shape[0]), desc="Evaluating QP cost surface"):
    for j in range(X.shape[1]):
        x_state = np.array([X[i, j], Y[i, j]])

        # --- Compute CLFs ---
        V1 = clf(x_state, goal1)
        V2 = clf(x_state, goal2)

        L_f_V1 = 2 * (x_state - goal1) @ dynamics.f(x_state)
        L_g_V1 = 2 * (x_state - goal1) @ dynamics.g(x_state)

        L_f_V2 = 2 * (x_state - goal2) @ dynamics.f(x_state)
        L_g_V2 = 2 * (x_state - goal2) @ dynamics.g(x_state)

        # --- Compute CBF ---
        h = cbf(x_state, obstacle, safe_radius)
        L_f_h = 2 * (x_state - obstacle) @ dynamics.f(x_state)
        L_g_h = 2 * (x_state - obstacle) @ dynamics.g(x_state)

        # --- Define QP variables ---
        u = cp.Variable(2)
        delta1 = cp.Variable(nonneg=True)
        delta2 = cp.Variable(nonneg=True)

        # --- Constraints: two CLFs + one CBF ---
        constraints = [
            L_f_V1 + L_g_V1 @ u + gamma * V1 <= delta1,
            L_f_V2 + L_g_V2 @ u + gamma * V2 <= delta2,
            L_f_h + L_g_h @ u + alpha * h >= 0,
            cp.norm(u, "inf") <= u_max
        ]

        # --- Objective ---
        objective = cp.Minimize(cp.sum_squares(u)
                                + lambda_delta * (cp.square(delta1) + cp.square(delta2)))
        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(solver=cp.OSQP, warm_start=True, verbose=False)
            if problem.status in ["optimal", "optimal_inaccurate"]:
                Z_qp[i, j] = problem.value
            else:
                Z_qp[i, j] = np.nan
        except Exception:
            Z_qp[i, j] = np.nan

# --- Replace NaNs with large value for plotting clarity ---
Z_qp = np.nan_to_num(Z_qp, nan=np.nanmax(Z_qp))

# --- Plot QP cost landscape ---
fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(X, Y, Z_qp, cmap="viridis", edgecolor="none", alpha=0.9)

# --- Add markers ---
def qp_val_at(x_state):
    V1 = clf(x_state, goal1)
    V2 = clf(x_state, goal2)
    H = cbf(x_state, obstacle, safe_radius)
    return V1 + V2 - H

z_goal1 = qp_val_at(goal1)
z_goal2 = qp_val_at(goal2)
z_obst = qp_val_at(obstacle)

offset = 0.05 * (np.nanmax(Z_qp) - np.nanmin(Z_qp))
ax.scatter(goal1[0], goal1[1], z_goal1 + offset, s=120, c="blue", label="Goal 1", depthshade=False)
ax.scatter(goal2[0], goal2[1], z_goal2 + offset, s=120, c="green", label="Goal 2", depthshade=False)
ax.scatter(obstacle[0], obstacle[1], z_obst + offset, s=160, c="red", marker="o", label="Obstacle", depthshade=False)

# Optional: draw obstacle radius
theta = np.linspace(0, 2*np.pi, 100)
ox = obstacle[0] + safe_radius * np.cos(theta)
oy = obstacle[1] + safe_radius * np.sin(theta)
oz = np.full_like(ox, z_obst + offset)
ax.plot(ox, oy, oz, "r--", linewidth=1.2)

# --- Labels and legend ---
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel(r"$J^*(x)$")
ax.set_title("QP Cost Landscape: CLF₁ + CLF₂ + CBF")
fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label="QP Cost")
ax.legend()
plt.tight_layout()
plt.show()
