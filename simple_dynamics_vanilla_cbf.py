import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
from cbfs import vanilla_cbf_circle as cbf
from cbfs import vanilla_clf as clf
from dynamics import SimpleDynamics
from sensor import ubiased_noisy_sensor as sensor
from tqdm import tqdm

# Define simulation parameters
dt = 0.1  # Time step
T = 30  # Number of steps
x_traj = []  # Store trajectory
u_traj = []  # Store controls

# Initial state (truth)
x_true = np.array([0, -4.0])  # Start position
goal1 = np.array([2.0, 2.0])  # Goal position
goal2 = np.array([-2.0, 2.0])

x_traj.append(x_true)

obstacle = np.array([0.0, 0.0])  # Obstacle position
safe_radius = 0.5  # Safety radius around the obstacle

data = {}
data["V1"] = []
data["V2"] = []
data["CBF"] = []

dynamics = SimpleDynamics()

# Simulation loop
for t in tqdm(range(T), desc="Simulating", unit="step"):
    # Get reading from sensor
    x_measured = sensor(x_true, t, std=0.001)

    x_estimated = x_measured

    # Optimization variables
    u = cp.Variable(2)
    delta = cp.Variable()

    # Compute CLF components based on belief (x_estimated)
    V1 = clf(x_estimated, goal1)
    L_f_V1 = 2 * (x_estimated - goal1) @ dynamics.f(x_estimated)
    L_g_V1 = 2 * (x_estimated - goal1) @ dynamics.g(x_estimated)
    gamma = 1.0  # CLF gain

    V2 = clf(x_estimated, goal2)
    L_f_V2 = 2 * (x_estimated - goal2) @ dynamics.f(x_estimated)
    L_g_V2 = 2 * (x_estimated - goal2) @ dynamics.g(x_estimated)

    # Compute CBF components based on belief (x_estimated)
    h = cbf(x_estimated, obstacle, safe_radius)
    L_f_h = 2 * (x_estimated - obstacle) @ dynamics.f(x_estimated)
    L_g_h = 2 * (x_estimated - obstacle) @ dynamics.g(x_estimated)
    alpha = 1.0  # CBF gain

    # Constraints
    constraints = [
        L_f_V1 + L_g_V1 @ u + gamma * V1 <= delta,  # CLF1 constraint 
        L_f_V2 + L_g_V2 @ u + gamma * V2 <= delta,  # CLF2 constraint 
        L_f_h + L_g_h @ u + alpha * h >= 0,  # CBF constraint 
        cp.norm(u, "inf") <= 1.0  # Control limit
    ]

    # Objective function (minimize control + CLF relaxation)
    lambda_delta = 10.0
    objective = cp.Minimize(cp.norm(u) ** 2 + lambda_delta * delta ** 2)

    # Solve QP
    problem = cp.Problem(objective, constraints)
    problem.solve()

    # Apply control to the true state (x_true)
    u_opt = np.array(u.value).flatten()
    x_true = x_true + (dynamics.f(x_true) + dynamics.g(x_true) @ u_opt)

    # Store for plotting
    x_traj.append(x_true.copy())
    u_traj.append(u_opt)
    data["V1"].append(V1)
    data["V2"].append(V2)
    data["CBF"].append(h)

# Convert to numpy arrays
x_traj = np.array(x_traj)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))  # 1 row, 2 columns

# --- Subplot 1: trajectory ---
ax1.plot(x_traj[:, 0], x_traj[:, 1], "b--", label="Trajectory (True state)")
ax1.scatter(goal1[0], goal1[1], c="g", marker="*", s=200, label="Goal 1")
ax1.scatter(goal2[0], goal2[1], c="g", marker="*", s=200, label="Goal 2")
ax1.scatter(obstacle[0], obstacle[1], c="r", marker="o", s=200, label="Obstacle")

circle = plt.Circle(obstacle, safe_radius, color="r", fill=False, linestyle="--")
ax1.add_patch(circle)
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_title("CLF-CBF QP-Controlled Trajectory (Belief-based)")
ax1.legend()
ax1.grid()

# --- Subplot 2: values over time ---
time = np.arange(T)
ax2.plot(time, data["V1"], marker="o", label="V1")
ax2.plot(time, data["V2"], marker="o", label="V2")
ax2.plot(time, data["CBF"], marker="o", label="CBF")

ax2.set_xlabel("Time step")
ax2.set_ylabel("Value")
ax2.set_title("V1, V2, and CBF vs Time")
ax2.legend()
ax2.grid()

plt.tight_layout()
plt.show()
