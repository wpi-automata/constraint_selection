import jax.numpy as jnp
from jax import jit, grad
from jaxopt import BoxOSQP as OSQP
import matplotlib.pyplot as plt
import numpy as np
from controls import vanilla_cbf_circle as cbf
from controls import vanilla_clf as clf
from dynamics import SimpleDynamics
from sensor import ubiased_noisy_sensor as sensor
from tqdm import tqdm
from deadlock_proximity import prox_func, signed_prox_func
from functools import partial

# Define simulation parameters
dt = 0.1  # Time step
N = 2000 # Total iterations
clf_slack_penalty = 10.0
clf_gain = 10.0 
cbf_gain = 1.0
U_MAX = 0.01*jnp.array([1.0, 1.0])
m = len(U_MAX) # control dim
var_dim = m + 1 # ctrl dim + slack variable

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
grad_h_list = []
D_list = []

# Initial state (truth)
x_true = np.array([-2.0, -1.0])
u_opt = np.zeros(2)
goal1 = np.array([0.0, 2.0])  # Goal position
goal2 = np.array([-2.0, 2.0])
x_traj.append(x_true)

obstacle = np.array([-1.0, 0.0])  # Obstacle position
safe_radius = 0.1  # Safety radius around the obstacle

data = {}
data["V1"] = []
data["V2"] = []
data["CBF"] = []

CLFs = [1, 2]
current_clf = 1

reached_goal = [False, False]
goal_switches = [(current_clf, 0)] # Stores selected goal, and sim iteration where goal was switched. Sim starts with goal 1 at initial location.

# Thresholds
min_dwell_time_threshold = 4.0 # sim seconds (1 sim second)
last_switch_time = 0.0 # make initial value of last_switch_time very small to enable switching
cbf_threshold = 0.00025
clf_completion_threshold = 0.1

dynamics = SimpleDynamics()
solver = OSQP()

grad_V = grad(clf, argnums=0) # ∇V(x)
grad_h = grad(cbf, argnums=0) # ∇h(x) 

fixed_goal_clf1 = partial(clf, goal=goal1)
fixed_goal_clf2 = partial(clf, goal=goal2)

def get_function_values(x, u_opt):
    # global goal1, goal2, obstacle, safe_radius

    # Record speed
    x_dot = (dynamics.f(x) + dynamics.g(x) @ u_opt)
    v_x = x_dot[0]
    v_y = x_dot[1]

    # Compute CLF components based on belief (x)
    V1 = clf(x, goal1)
    grad_V1_x = grad_V(x, goal1)
    L_f_V1 = jnp.dot(grad_V1_x.T, dynamics.f(x))
    L_g_V1 = jnp.dot(grad_V1_x.T, dynamics.g(x))

    V2 = clf(x, goal2)
    grad_V2_x = grad_V(x, goal2)
    L_f_V2 = jnp.dot(grad_V2_x.T, dynamics.f(x))
    L_g_V2 = jnp.dot(grad_V2_x.T, dynamics.g(x))

    # Compute CBF components based on belief (x)
    h = cbf(x, obstacle, safe_radius)
    grad_h_x = grad_h(x, obstacle, safe_radius)
    L_f_h = jnp.dot(grad_h_x.T, dynamics.f(x))
    L_g_h = jnp.dot(grad_h_x.T, dynamics.g(x))

    return v_x, v_y, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h, grad_V1_x, grad_V2_x, grad_h_x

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
grad_V_value = None

end_iter = N - 1 # In case the simulation DOESN'T exit early, end_iter will just fall back on the default value: the max number of iterations.

# Simulation loop
for k in tqdm(range(N), desc="Simulating"):
    t = k * dt

    # Get reading from sensor
    x_measured = sensor(x_true, t, std=0.001)

    v_x, v_y, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h, grad_V1, grad_V2, grad_h_x = get_function_values_cpu(x_measured, u_opt)

    if V is None and L_f_V is None and L_g_V is None:
        V = V1
        L_f_V = L_f_V1
        L_g_V = L_g_V1
        grad_V_value = grad_V1

    time_constraint = t - last_switch_time >= min_dwell_time_threshold
    cbf_constraint = h <= cbf_threshold

    g_list.append(dynamics.g(x_measured))
    L_f_h_list.append(L_f_h)
    L_g_h_list.append(L_g_h)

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
        
        print(f"Switching to CLF {current_clf} at t = {t:.2f} and x = {x_measured.round(2)}")

    if current_clf != CLFs[1] and reached_goal[0] == True and reached_goal[1] == False:
        current_clf = CLFs[1]

        goal_switches.append((current_clf, k))
        print(f"[Compl] Switching to CLF {current_clf} at t = {t:.2f} and x = {x_measured.round(2)}")

    elif current_clf != CLFs[0] and reached_goal[1] == True and reached_goal [0] == False:
        current_clf = CLFs[0]

        goal_switches.append((current_clf, k))
        print(f"[Compl] Switching to CLF {current_clf} at t = {t:.2f} and x = {x_measured.round(2)}")

    if current_clf == CLFs[0]:
        V = V1
        L_f_V = L_f_V1
        L_g_V = L_g_V1
        grad_V_value = grad_V1

    elif current_clf == CLFs[1]:
        V = V2
        L_f_V = L_f_V2
        L_g_V = L_g_V2
        grad_V_value = grad_V2
    
    # D1 = prox_func(x_measured, 
    #         Q=jnp.eye(len(x_measured)),
    #         clf=fixed_goal_clf1,
    #         f=dynamics.f(x_measured),
    #         g=dynamics.g(x_measured),
    #         grad_h = grad_h_x)
    
    # D2 = prox_func(x_measured, 
    #         Q=jnp.eye(len(x_measured)),
    #         clf=fixed_goal_clf2,
    #         f=dynamics.f(x_measured),
    #         g=dynamics.g(x_measured),
    #         grad_h = grad_h_x)

    D1 = signed_prox_func(x_measured, 
            clf=fixed_goal_clf1,
            grad_h = grad_h_x)
    
    D2 = signed_prox_func(x_measured, 
            clf=fixed_goal_clf2,
            grad_h = grad_h_x)
        
    v_x_list.append(v_x)
    v_y_list.append(v_y)
    D_list.append([D1, D2])

    L_f_V_list.append(L_f_V)
    L_g_V_list.append(L_g_V)
    grad_V_list.append(grad_V_value)
    grad_h_list.append(grad_h_x)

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

# --- THIRD FIGURE: g, grad_V, and D over time ---
g_array = np.array(g_list).reshape(len(time), -1)
grad_V_array = np.array(grad_V_list)
D_array = np.array(D_list)  # scalar list → 1D array

# Create 3 vertically stacked plots
fig_gv, axs_gv = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
ax_gradh, ax_gradV, ax_D = axs_gv

grad_h_array = np.array(grad_h_list)

# --- Plot ∇h(x) components ---
for i, (goal_id, start_idx) in enumerate(goal_switches):
    color = goal_colors.get(goal_id, "gray")
    end_idx = goal_switches[i + 1][1] if i + 1 < len(goal_switches) else len(time) - 1
    t_seg = time[start_idx:end_idx + 1]
    gradh_seg = grad_h_array[start_idx:end_idx + 1]
    ax_gradh.plot(t_seg, gradh_seg[:, 0], color=color, label=f"∂h/∂x" if i == 0 else "")
    if gradh_seg.shape[1] > 1:
        ax_gradh.plot(t_seg, gradh_seg[:, 1], color=color, linestyle="--", label=f"∂h/∂y" if i == 0 else "")

ax_gradh.set_title("Gradient of h over time")
ax_gradh.set_ylabel("∇h components")
ax_gradh.grid(True)
ax_gradh.legend(loc="upper right")

seen = set()
# --- Plot ∇V(x) components ---
for i, (goal_id, start_idx) in enumerate(goal_switches):
    color = goal_colors.get(goal_id, "gray")
    end_idx = goal_switches[i + 1][1] if i + 1 < len(goal_switches) else len(time) - 1
    t_seg = time[start_idx:end_idx + 1]
    grad_seg = grad_V_array[start_idx:end_idx + 1]
    
    # Only add label once per CLF
    label1 = f"∂V/∂x (CLF {goal_id})" if goal_id not in seen else None
    label2 = f"∂V/∂y (CLF {goal_id})" if goal_id not in seen else None
    seen.add(goal_id)

    ax_gradV.plot(t_seg, grad_seg[:, 0], color=color, label=label1)
    ax_gradV.plot(t_seg, grad_seg[:, 1], color=color, linestyle="--", label=label2)

ax_gradV.set_title("Gradient of V over time")
ax_gradV.set_ylabel("∇V components")
ax_gradV.grid(True)
ax_gradV.legend(loc="upper right")   # <-- Added legend here

# --- Plot D_list (scalar) ---
n_clfs = D_array.shape[1] if D_array.ndim > 1 else 1

clf_ids = list(goal_colors.keys())
clf_colors = [goal_colors[cid] for cid in clf_ids[:n_clfs]]

for j in range(n_clfs):
    color = clf_colors[j % len(clf_colors)]
    ax_D.plot(time, D_array[:, j], color=color, linewidth=1.8, label=f"D({j+1})")

ax_D.set_title("D per CLF over time")
ax_D.set_xlabel("Time (s)")
ax_D.set_ylabel("D value")
ax_D.grid(True)
ax_D.legend(loc="upper right")

# Optional: remove global legend since each subplot now has its own
fig_gv.suptitle("∇h(x), ∇V(x), and D(t) over Time (Color-Coded by Active CLF)")
plt.tight_layout()
plt.show()




