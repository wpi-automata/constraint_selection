import jax.numpy as jnp
from jax import jit
from jaxopt import BoxOSQP as OSQP
import matplotlib.pyplot as plt
import numpy as np
from cbfs import vanilla_cbf_circle as cbf
from cbfs import vanilla_clf as clf
from dynamics import SimpleDynamics
from sensor import ubiased_noisy_sensor as sensor
from tqdm import tqdm

# Define simulation parameters
dt = 0.1  # Time step
N = 575 # Total iterations
clf_slack_penalty = 10.0
clf_gain = 10.0 
cbf_gain = 1.0
U_MAX = jnp.array([1.0, 1.0])
m = len(U_MAX) # control dim
var_dim = m + 1 # ctrl dim + slack variable

x_traj = []  # Store trajectory
u_traj = []  # Store controls
v_x_list = []
v_y_list = []
u_opt_list = []

# Initial state (truth)
x_true = np.array([0.0, -1.0])
u_opt = np.zeros(2)
goal1 = np.array([0.0, 2.0])  # Goal position
goal2 = np.array([-2.0, 2.0])
x_traj.append(x_true)

obstacle = np.array([0.0, 0.0])  # Obstacle position
safe_radius = 0.5  # Safety radius around the obstacle

data = {}
data["V1"] = []
data["V2"] = []
data["CBF"] = []

CLFs = [1, 2]
current_clf = 1

goal_switches = [(current_clf, 0)] # Stores selected goal, and sim iteration where goal was switched. Sim starts with goal 1 at initial location.

# Thresholds
speed_threshold = 0.001 # empirically determined
min_dwell_time_threshold = 4.0 # sim seconds (1 sim second)
last_switch_time = 0.0 # make initial value of last_switch_time very small to enable switching
cbf_threshold = 0.00025

dynamics = SimpleDynamics()
solver = OSQP()

def get_function_values(x, u_opt):
    # global goal1, goal2, obstacle, safe_radius

    # Asses speed for switching logic
    x_dot = (dynamics.f(x) + dynamics.g(x) @ u_opt)
    v_x = x_dot[0]
    v_y = x_dot[1]

    # Compute CLF components based on belief (x)
    V1 = clf(x, goal1)
    L_f_V1 = 2 * (x - goal1) @ dynamics.f(x)
    L_g_V1 = 2 * (x - goal1) @ dynamics.g(x)

    V2 = clf(x, goal2)
    L_f_V2 = 2 * (x - goal2) @ dynamics.f(x)
    L_g_V2 = 2 * (x - goal2) @ dynamics.g(x)

    # Compute CBF components based on belief (x)
    h = cbf(x, obstacle, safe_radius)
    L_f_h = 2 * (x - obstacle) @ dynamics.f(x)
    L_g_h = 2 * (x - obstacle) @ dynamics.g(x)

    return v_x, v_y, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h

def solve_qp(V, L_f_V, L_g_V, h, L_f_h, L_g_h):
    # QP Matrices
    Q = jnp.eye(var_dim)
    Q = Q.at[-1, -1].set(2*clf_slack_penalty)

    c = jnp.zeros(3)  # No linear cost term (nominal control is accounted for in CLFs)
    
    A = jnp.vstack([
        jnp.concatenate((L_g_V, jnp.array([-1.0])))[None, :],
        jnp.concatenate((-L_g_h, jnp.array([0.0])))[None, :],
        jnp.eye(var_dim)
    ])
   
    u = jnp.hstack([
        (-L_f_V - clf_gain * V).squeeze(),
        (L_f_h.squeeze() + cbf_gain * h).squeeze(), # CBF constraint
        U_MAX, 
        jnp.inf # no upper limit on slack
    ])

    l = jnp.hstack([
        -jnp.inf, # No lower limit on CLF condition
        -jnp.inf, # No lower limit on CBF condition
        -U_MAX,
        0.0 # slack can't be negative
    ])

    sol = solver.run(params_obj=(Q, c), params_eq=A, params_ineq=(l, u)).params
    return sol


get_function_values_cpu = jit(get_function_values, backend='cpu')
solve_qp_cpu = jit(solve_qp, backend='cpu')

V = None
L_f_V = None
L_g_V = None

# Simulation loop
for k in tqdm(range(N), desc="Simulating"):
    t = k * dt

    # Get reading from sensor
    x_measured = sensor(x_true, t, std=0.001)

    v_x, v_y, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h = get_function_values_cpu(x_measured, u_opt)

    if V is None and L_f_V is None and L_g_V is None:
        V = V1
        L_f_V = L_f_V1
        L_g_V = L_g_V1

    speed_constraint = jnp.sqrt(v_x**2 + v_y**2) <= speed_threshold
    time_constraint = t - last_switch_time >= min_dwell_time_threshold
    cbf_constraint = h <= cbf_threshold
    
    # print(f"Speed constraint: {speed_constraint}, Time Constraint: {time_constraint}, CBF Constraint: {cbf_constraint}")
    if time_constraint and cbf_constraint:
        last_switch_time = t

        if current_clf == CLFs[0]:
            current_clf = CLFs[1]
            V = V2
            L_f_V = L_f_V2
            L_g_V = L_g_V2
        elif current_clf == CLFs[1]:
            current_clf = CLFs[0]
            V = V1
            L_f_V = L_f_V1
            L_g_V = L_g_V1

        goal_switches.append((current_clf, k))
        
        print(f"Switching to CLF {current_clf} at t = {t:.2f} and x = {x_measured.round(2)}")

    v_x_list.append(v_x)
    v_y_list.append(v_y)

    sol = solve_qp_cpu(V, L_f_V, L_g_V,
                     h, L_f_h, L_g_h)

    u_sol = jnp.array([sol.primal[0][:2]]).reshape(-1, 1)
    u_opt = jnp.clip(u_sol, -U_MAX.reshape(-1,1), U_MAX.reshape(-1,1)).flatten()

    u_opt_list.append(u_opt)
    
    x_true = x_true + (dynamics.f(x_true) + dynamics.g(x_true) @ u_opt)

    # Store for plotting
    x_traj.append(x_true.copy())
    u_traj.append(u_opt)
    data["V1"].append(V1)
    data["V2"].append(V2)
    data["CBF"].append(h)

# Convert to numpy arrays
x_traj = np.array(x_traj)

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
time = np.arange(N) * dt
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

ax4.plot(time, u_opt_array[:, 0], label="u₁")
ax4.plot(time, u_opt_array[:, 1], label="u₂")
ax4.set_xlabel("Time (s)")
ax4.set_ylabel("Control input")
ax4.set_title("Optimal control inputs over time")
ax4.legend()
ax4.grid(True)

# plt.tight_layout()
plt.show()
