import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
from controls import vanilla_cbf_circle as cbf
from controls import vanilla_clf as clf
from dynamics import SimpleDynamics
from sensor import ubiased_noisy_sensor as sensor
from tqdm import tqdm

# Define simulation parameters
dt = 0.1  # Time step
N = 1000 # Total iterations
u_max = 1.0
end_iter = N-1

x_traj = []  # Store trajectory
u_traj = []  # Store controls
v_x_list = []
v_y_list = []
u_opt_list = []

L_f_V_list = []
L_g_V_list = []
L_f_h_list = []
L_g_h_list = []
g_list = []
grad_V_list = []

# Initial state (truth)
x_true = np.array([0.0, -1.0])
u_opt = np.zeros(2)
goal1 = np.array([0.0, 2.0])  # Goal position
goal2 = np.array([-2.0, 2.0])
x_traj.append(x_true)

obstacle = np.array([0.0, 0.0])  # Obstacle position
safe_radius = 0.1  # Safety radius around the obstacle

data = {}
data["V1"] = []
data["V2"] = []
data["CBF"] = []

CLFs = [1, 2]
reached_goal = [False, False]
current_clf = 1

goal_switches = [(current_clf, 0)] # Stores selected goal, and sim iteration where goal was switched. Sim starts with goal 1 at initial location.

# Thresholds
min_dwell_time_threshold = 4.0 # sim seconds (1 sim second)
last_switch_time = 0.0 # make initial value of last_switch_time very small to enable switching
cbf_threshold = 0.00025
clf_completion_threshold = 0.1

dynamics = SimpleDynamics()

end_iter = N - 1 # In case the simulation DOESN'T exit early, end_iter will just fall back on the default value: the max number of iterations.

# Simulation loop
for k in tqdm(range(N), desc="Simulating"):
    t = k * dt

    # Get reading from sensor
    x_measured = sensor(x_true, t, std=0.001)

    x_estimated = x_measured

    # Record speed
    x_dot = (dynamics.f(x_estimated) + dynamics.g(x_estimated) @ u_opt)
    v_x = x_dot[0]
    v_y = x_dot[1]

    # Compute CLF components based on belief (x_estimated)
    V1 = clf(x_estimated, goal1)
    L_f_V1 = 2 * (x_estimated - goal1) @ dynamics.f(x_estimated)
    L_g_V1 = 2 * (x_estimated - goal1) @ dynamics.g(x_estimated)
    gamma = 10.0  # CLF gain

    V2 = clf(x_estimated, goal2)
    L_f_V2 = 2 * (x_estimated - goal2) @ dynamics.f(x_estimated)
    L_g_V2 = 2 * (x_estimated - goal2) @ dynamics.g(x_estimated)

    # Compute CBF components based on belief (x_estimated)
    h = cbf(x_estimated, obstacle, safe_radius)
    L_f_h = 2 * (x_estimated - obstacle) @ dynamics.f(x_estimated)
    L_g_h = 2 * (x_estimated - obstacle) @ dynamics.g(x_estimated)
    alpha = 1.0  # CBF gain

    time_constraint = t - last_switch_time >= min_dwell_time_threshold
    cbf_constraint = h <= cbf_threshold

    if not reached_goal[0] and V1 <= clf_completion_threshold:
        reached_goal[0] = True
        print(f"Reached goal 1 at {t}")

    if not reached_goal[1] and V2 <= clf_completion_threshold:
        reached_goal[1] = True
        print(f"Reached goal 2 at {t}")

    if time_constraint and cbf_constraint:
        last_switch_time = t

        if current_clf == CLFs[0]:
            current_clf = CLFs[1]
        elif current_clf == CLFs[1]:
            current_clf = CLFs[0]

        goal_switches.append((current_clf, k))
        
        print(f"[Const] Switching to CLF {current_clf} at t = {t:.2f} and x = {x_estimated.round(2)}")
        

    if current_clf != CLFs[1] and reached_goal[0] == True and reached_goal[1] == False:
        current_clf = CLFs[1]

        goal_switches.append((current_clf, k))
        print(f"[Compl] Switching to CLF {current_clf} at t = {t:.2f} and x = {x_estimated.round(2)}")

    elif current_clf != CLFs[0] and reached_goal[1] == True and reached_goal [0] == False:
        current_clf = CLFs[0]

        goal_switches.append((current_clf, k))
        print(f"[Compl] Switching to CLF {current_clf} at t = {t:.2f} and x = {x_estimated.round(2)}")

    v_x_list.append(x_dot[0])
    v_y_list.append(x_dot[1])

    # Optimization variables
    u = cp.Variable(2)
    delta = cp.Variable(nonneg=True)
    
    # Constraints
    constraints = [
        L_f_h + L_g_h @ u + alpha * h >= 0,  # CBF constraint 
        cp.norm(u, "inf") <= u_max # Control limit
    ]

    # Choose clf constraint
    if current_clf == 1:
        constraints.append(L_f_V1 + L_g_V1 @ u + gamma * V1 <= delta)
        L_f_V_list.append(L_f_V1)
        L_g_V_list.append(L_g_V1)
        grad_V_list.append(2 * (x_estimated - goal1))
    elif current_clf == 2:
        constraints.append(L_f_V2 + L_g_V2 @ u + gamma * V2 <= delta)
        L_f_V_list.append(L_f_V2)
        L_g_V_list.append(L_g_V2)
        grad_V_list.append(2 * (x_estimated - goal2))

    g_list.append(dynamics.g(x_measured))
    L_f_h_list.append(L_f_h)
    L_g_h_list.append(L_g_h)

    # Objective function (minimize control + CLF relaxation)
    lambda_delta = 10.0
    objective = cp.Minimize(cp.norm(u) ** 2 + lambda_delta * delta ** 2)

    # Solve QP
    problem = cp.Problem(objective, constraints)
    problem.solve()

    # Apply control to the true state (x_true)
    u_opt = np.array(u.value).flatten()

    if u.value is None:
        print(f"[WARN] CVX failed at step {k}, t={t:.2f}")
        print(f"Status: {problem.status}")
        u_opt = np.zeros(2)
    else:
        u_opt = np.array(u.value).flatten()

    u_opt_list.append(u_opt)
    
    x_true = x_true + (dynamics.f(x_true) + dynamics.g(x_true) @ u_opt)

    # Store for plotting
    x_traj.append(x_true.copy())
    u_traj.append(u_opt)
    data["V1"].append(V1)
    data["V2"].append(V2)
    data["CBF"].append(h)

    if reached_goal[0] == True and reached_goal[1] == True:
        end_iter = k
        print(f"Completion time: {t}")
        break

# Convert to numpy arrays
x_traj = np.array(x_traj)

# --- FIRST FIGURE: Trajectory and controls ---

fig, axs = plt.subplots(2, 2, figsize=(18, 18))
ax1, ax2, ax3, ax4 = axs.flatten()

goal_colors = {1: "blue", 2: "green"}

# --- Subplot 1: trajectory ---
# Plot goals
goals = [goal1, goal2]
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=list(goal_colors.values()))
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]  # default color cycle

for i, goal in enumerate(goals, start=1):
    gx, gy = goal
    color = colors[(i - 1) % len(colors)]  # cycle through preset colors

    # Circle + number
    circle = plt.Circle((gx, gy), 0.1, color=color, fill=False, linewidth=2)
    ax1.add_patch(circle)
    ax1.text(gx, gy, str(i), color="black", fontsize=10,
             ha="center", va="center", weight="bold")

x = x_traj[:, 0]
y = x_traj[:, 1]

# Plot quiver trajectory colored by goal pursued
for i, (goal_id, start_idx) in enumerate (goal_switches):
    color = goal_colors.get(goal_id)

    # If this is not the last goal segment of the trajectory, select idx of next segment as the end for this one
    if i + 1 < len(goal_switches): 
        end_idx = goal_switches[i+1][1]
    else:
        end_idx = len(x) - 1

    # Extract segment
    x_seg = x[start_idx:end_idx + 1]
    y_seg = y[start_idx:end_idx + 1]

    POINT_SPACING = 20 # How many points to skip in trajectory for plotting
    if POINT_SPACING == 0:
        x_sampled = x_seg
        y_sampled = y_seg
    else:
        x_sampled = x_seg[::POINT_SPACING]
        y_sampled = y_seg[::POINT_SPACING]

    x_diff = np.diff(x_sampled)
    y_diff = np.diff(y_sampled)
    x_quiver = x_sampled[:-1]
    y_quiver = y_sampled[:-1]

    ax1.quiver(
               x_quiver, y_quiver,
               x_diff, y_diff,
               angles='xy', scale_units='xy',
               scale=1.0, color=color,
            #    width=0.01, headwidth=6, headlength=10, headaxislength=12,
               label=f"Trajectory (Goal {goal_id})")

# Plot safety information
ax1.scatter(obstacle[0], obstacle[1], c="r", marker="o", s=200, label="Obstacle")
circle = plt.Circle(obstacle, safe_radius, color="r", fill=False, linestyle="--")
ax1.add_patch(circle)

# --- Clean legend to remove duplicates ---
handles, labels = ax1.get_legend_handles_labels()
unique = dict(zip(labels, handles))
ax1.legend(unique.values(), unique.keys())
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_title("System Trajectory")
ax1.grid()

# --- Subplot 2: values over time ---
time = np.arange(end_iter+1) * dt
ax2.plot(time, data["V1"], label="V1", color=goal_colors[1])
ax2.plot(time, data["V2"], label="V2", color=goal_colors[2])
ax2.plot(time, data["CBF"], label="CBF", color="red")

ax2.set_xlabel("Time step")
ax2.set_ylabel("Value")
ax2.set_title("V1, V2, and CBF vs Time")
ax2.legend()
ax2.grid()

# --- Subplot 3: v_x, v_y, and 2-norm ---
v_x = np.array(v_x_list)
v_y = np.array(v_y_list)
v_norm = np.sqrt(v_x**2 + v_y**2)

ax3.plot(time, v_x, label="v_x")
ax3.plot(time, v_y, label="v_y")
ax3.plot(time, v_norm, label="‖v‖₂", linestyle="--", linewidth=2)

ax3.set_xlabel("Time step")
ax3.set_ylabel("Velocity")
ax3.set_title("Velocity Components and 2-Norm")
ax3.legend()
ax3.grid()

# --- Subplot 4: u_opt ---
u_opt_array = np.array(u_opt_list)  # shape: (N, 2)

ax4.plot(time, u_opt_array[:, 0], label="x_dot")
ax4.plot(time, u_opt_array[:, 1], label="y_dot")
ax4.set_xlabel("Time (s)")
ax4.set_ylabel("Control input")
ax4.set_title("Optimal control inputs over time")
ax4.legend()
ax4.grid(True)

# --- SECOND FIGURE: Lie Derivatives color-coded by active CLF ---

# Assume you have arrays:
# L_f_V, L_g_V, L_f_h, L_g_h (all same length as 'time')
# e.g.:
L_f_V = np.array(L_f_V_list)
L_g_V = np.array(L_g_V_list)
L_f_h = np.array(L_f_h_list)
L_g_h = np.array(L_g_h_list)

fig_ld, axs_ld = plt.subplots(2, 2, figsize=(14, 8))
(ax_LfV, ax_LgV), (ax_Lfh, ax_Lgh) = axs_ld
axes = [
    (ax_LfV, L_f_V, r"$L_f V$"),
    (ax_LgV, L_g_V, r"$L_g V$"),
    (ax_Lfh, L_f_h, r"$L_f h$"),
    (ax_Lgh, L_g_h, r"$L_g h$"),
]

for ax, data_arr, label in axes:
    for i, (goal_id, start_idx) in enumerate(goal_switches):
        color = goal_colors.get(goal_id, "gray")
        end_idx = goal_switches[i + 1][1] if i + 1 < len(goal_switches) else len(time) - 1
        t_seg = time[start_idx:end_idx + 1]
        y_seg = data_arr[start_idx:end_idx + 1]
        ax.plot(t_seg, y_seg, color=color, label=f"CLF {goal_id}" if i == 0 else "")
    ax.set_title(label)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Value")
    ax.grid(True)

# clean legend
handles, labels = axs_ld[0, 0].get_legend_handles_labels()
unique = dict(zip(labels, handles))
fig_ld.legend(unique.values(), unique.keys(), loc="upper right")

fig_ld.suptitle("Lie Derivatives over Time (Color-Coded by Active CLF)")
plt.tight_layout()

# --- THIRD FIGURE: g and grad_V components over time ---
g_array = np.array(g_list).reshape(len(time), -1)
grad_V_array = np.array(grad_V_list)

fig_gv, axs_gv = plt.subplots(2, 1, figsize=(10, 8))
ax_g, ax_gradV = axs_gv

# --- Plot g(x) components ---
for i, (goal_id, start_idx) in enumerate(goal_switches):
    color = goal_colors.get(goal_id, "gray")
    end_idx = goal_switches[i + 1][1] if i + 1 < len(goal_switches) else len(time) - 1
    t_seg = time[start_idx:end_idx + 1]
    g_seg = g_array[start_idx:end_idx + 1]
    ax_g.plot(t_seg, g_seg[:, 0], color=color, label=f"g₁ (CLF {goal_id})" if i == 0 else "")
    if g_seg.shape[1] > 1:
        ax_g.plot(t_seg, g_seg[:, 1], color=color, linestyle="--", label=f"g₂ (CLF {goal_id})" if i == 0 else "")

ax_g.set_title("Control vector g(x) components over time")
ax_g.set_xlabel("Time (s)")
ax_g.set_ylabel("g components")
ax_g.grid(True)

# --- Plot ∇V(x) components ---
for i, (goal_id, start_idx) in enumerate(goal_switches):
    color = goal_colors.get(goal_id, "gray")
    end_idx = goal_switches[i + 1][1] if i + 1 < len(goal_switches) else len(time) - 1
    t_seg = time[start_idx:end_idx + 1]
    grad_seg = grad_V_array[start_idx:end_idx + 1]
    ax_gradV.plot(t_seg, grad_seg[:, 0], color=color, label=f"∂V/∂x₁ (CLF {goal_id})" if i == 0 else "")
    ax_gradV.plot(t_seg, grad_seg[:, 1], color=color, linestyle="--", label=f"∂V/∂x₂ (CLF {goal_id})" if i == 0 else "")

ax_gradV.set_title("Gradient of V over time")
ax_gradV.set_xlabel("Time (s)")
ax_gradV.set_ylabel("∇V components")
ax_gradV.grid(True)

# Clean legend
handles, labels = ax_g.get_legend_handles_labels()
unique = dict(zip(labels, handles))
fig_gv.legend(unique.values(), unique.keys(), loc="upper right")

fig_gv.suptitle("g(x) and ∇V(x) over Time (Color-Coded by Active CLF)")
plt.tight_layout()
plt.show()

