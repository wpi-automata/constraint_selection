import numpy as np
from tqdm import tqdm
from functools import partial

import jax.numpy as jnp
from jax.scipy.stats import norm
from jax import jit, grad
from jaxopt import BoxOSQP as OSQP

from Core.controls import vanilla_cbf_circle as cbf
from Core.controls import vanilla_clf as clf

from Sim.sim_setup import *
from Sim.deadlock_proximity import signed_prox_func, prox_func

from Plotting.plot_utils import sim_info, plot_trajectory

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

np.set_printoptions(precision=3, suppress=True) # for printing np arrays with precision 3

TEXTSIZE = 12

def sim(sim_params, case):

    (
        dt, N, clf_slack_penalty, safe_radius,
        clf_gain, cbf_gain, U_MAX, m, var_dim,
        dynamics,
        min_dwell_time_threshold, last_switch_time,
        cbf_threshold, goal_completion_threshold,
        similarity_angle_threshold,
        x_true, u_opt, goal1, goal2, obstacle
    ) = (
        sim_params["dt"], sim_params["N"],
        sim_params["clf_slack_penalty"], sim_params["safe_radius"],
        sim_params["clf_gain"], sim_params["cbf_gain"],
        sim_params["U_MAX"], sim_params["m"], sim_params["var_dim"],
        sim_params["dynamics"],
        sim_params["min_dwell_time_threshold"], sim_params["last_switch_time"],
        sim_params["cbf_threshold"], sim_params["goal_completion_threshold"],
        sim_params["similarity_angle_threshold"],
        sim_params["x_true"], sim_params["u_opt"],
        sim_params["goal1"], sim_params["goal2"], sim_params["obstacle"],
    )

    solver = OSQP()

    logs = []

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
    cos_sim_list = []
    d_list = []
    

    data = {}
    data["V1"] = []
    data["V2"] = []
    data["CBF"] = []

    x_traj.append(x_true)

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

    # In the beginning, select the CLF that's easier to reach
    V = None
    L_f_V = None
    L_g_V = None
    grad_V_value = None
    similarity_angle = None

    CLFs = [1, 2]
    v_x, v_y, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h, grad_V1, grad_V2, grad_h_x = get_function_values(x_true, u_opt)

    clf_values = np.array([V1, V2])
    reached_goal = [False, False]

    # D1 = norm.pdf(h, loc=0.0, scale=0.4)*signed_prox_func(x_true, 
    #             clf=fixed_goal_clf1,
    #             grad_h = grad_h_x)
        
    # D2 = norm.pdf(h, loc=0.0, scale=0.4)*signed_prox_func(x_true, 
    #         clf=fixed_goal_clf2,
    #         grad_h = grad_h_x)

    cos_sim_1 = signed_prox_func(x_true, clf=fixed_goal_clf1, grad_h = grad_h_x)
    cos_sim_2 = signed_prox_func(x_true, clf=fixed_goal_clf2, grad_h = grad_h_x)

    d1 = prox_func(x=x_true, Q=jnp.eye(len(x_true)), clf=fixed_goal_clf1,
                  f=dynamics.f(x_true), g=dynamics.g(x_true), grad_h = grad_h_x)

    d2 = prox_func(x=x_true, Q=jnp.eye(len(x_true)), clf=fixed_goal_clf2,
                  f=dynamics.f(x_true), g=dynamics.g(x_true), grad_h = grad_h_x)

    # if V2 < V1:
    #     current_clf = CLFs[1]
    #     V = V2
    #     L_f_V = L_f_V2
    #     L_g_V = L_g_V2
    #     grad_V_value = grad_V2
    #     similarity_angle = D2
    # else:
    #     current_clf = CLFs[0]
    #     V = V1
    #     L_f_V = L_f_V1
    #     L_g_V = L_g_V1
    #     grad_V_value = grad_V1
    #     similarity_angle = D1
    current_clf = CLFs[0]
    V = V1
    L_f_V = L_f_V1
    L_g_V = L_g_V1
    grad_V_value = grad_V1
    similarity_angle = cos_sim_1

    combined_condition = False

    cbf_constraint = h <= cbf_threshold
    similarity_angle_constraint = similarity_angle >= 1.0 - similarity_angle_threshold 

    if case == "barrier":
        combined_condition = cbf_constraint
    elif case == "cos_sim":
        combined_condition = similarity_angle_constraint
    elif case == "mixed":
        combined_condition = cbf_constraint or similarity_angle_constraint
    
    if combined_condition:
        if current_clf == CLFs[0] and not reached_goal[1]:
            current_clf = CLFs[1]
        elif current_clf == CLFs[1]  and not reached_goal[0]:
            current_clf = CLFs[0]

    goal_switches = {}
    goal_switches[0] = current_clf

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

    end_iter = N - 1 # In case the simulation DOESN'T exit early, end_iter will just fall back on the default value: the max number of iterations.

    # Simulation loop
    for k in tqdm(range(N), desc="Simulating"):
        t = k * dt

        v_x, v_y, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h, grad_V1, grad_V2, grad_h_x = get_function_values_cpu(x_true, u_opt)

        clf_values[0] = V1
        clf_values[1] = V2

        # norm.pdf(h, loc=0.0, scale=0.4)*
        cos_sim_1 = signed_prox_func(x_true, 
                clf=fixed_goal_clf1,
                grad_h = grad_h_x)
        
        cos_sim_2 = signed_prox_func(x_true, 
                clf=fixed_goal_clf2,
                grad_h = grad_h_x)

        d1 = prox_func(x=x_true, Q=jnp.eye(len(x_true)), clf=fixed_goal_clf1,
                          f=dynamics.f(x_true), g=dynamics.g(x_true), grad_h = grad_h_x)
        
        d2 = prox_func(x=x_true, Q=jnp.eye(len(x_true)), clf=fixed_goal_clf2,
                        f=dynamics.f(x_true), g=dynamics.g(x_true), grad_h = grad_h_x)

        v_x_list.append(v_x)
        v_y_list.append(v_y)
        cos_sim_list.append([cos_sim_1, cos_sim_2])
        d_list.append([d1, d2])
        grad_h_list.append(grad_h_x)

        if V is None and L_f_V is None and L_g_V is None and similarity_angle is None:
            V = V1
            L_f_V = L_f_V1
            L_g_V = L_g_V1
            grad_V_value = grad_V1
            similarity_angle = cos_sim_1

        g_list.append(dynamics.g(x_true))
        L_f_h_list.append(L_f_h)
        L_g_h_list.append(L_g_h)

        if not reached_goal[0] and np.linalg.norm(x_true[:2] - goal1) <= goal_completion_threshold:
            reached_goal[0] = True
            logs.append(f"Reached goal 1 at {t:.3f} and x = {np.round(x_true, 3)}")

        if not reached_goal[1] and np.linalg.norm(x_true[:2] - goal2) <= goal_completion_threshold:
            reached_goal[1] = True
            logs.append(f"Reached goal 2 at {t:.3f} and x = {np.round(x_true, 3)}")

        if not case == "no_switch":

            time_constraint = t - last_switch_time >= min_dwell_time_threshold

            similarity_angle_constraint = similarity_angle >= 1.0 - similarity_angle_threshold 

            if case == "barrier":
                combined_condition = cbf_constraint
            elif case == "cos_sim":
                combined_condition = similarity_angle_constraint
            elif case == "mixed":
                combined_condition = cbf_constraint or similarity_angle_constraint
            
            if time_constraint:
                if combined_condition:
                    last_switch_time = t

                    if current_clf == CLFs[0] and not reached_goal[1]:
                        current_clf = CLFs[1]
                    elif current_clf == CLFs[1]  and not reached_goal[0]:
                        current_clf = CLFs[0]

                    goal_switches[k] = current_clf
                    logs.append(f"[CBF/Sim_Ang] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_true, 3)}")
                # else:
                #     smallest_clf = np.argmin(clf_values)
                #     if smallest_clf != clf_values[current_clf - 1] and not reached_goal[smallest_clf]:
                #             current_clf = int(smallest_clf) + 1
                #             goal_switches[k] = current_clf
                #             logs.append(f"[Smallest_CLF] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_true, 3)}")

        if current_clf != CLFs[1] and reached_goal[0] == True and reached_goal[1] == False:
            current_clf = CLFs[1]

            goal_switches[k] = current_clf
            logs.append(f"[Compl] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_true, 3)}")

        elif current_clf != CLFs[0] and reached_goal[1] == True and reached_goal [0] == False:
            current_clf = CLFs[0]

            goal_switches[k] = current_clf
            logs.append(f"[Compl] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_true, 3)}")

        if current_clf == CLFs[0]:
            V = V1
            L_f_V = L_f_V1
            L_g_V = L_g_V1
            grad_V_value = grad_V1
            similarity_angle = cos_sim_1

        elif current_clf == CLFs[1]:
            V = V2
            L_f_V = L_f_V2
            L_g_V = L_g_V2
            grad_V_value = grad_V2
            similarity_angle = cos_sim_2
        
        L_f_V_list.append(L_f_V)
        L_g_V_list.append(L_g_V)
        grad_V_list.append(grad_V_value)
        
        sol = solve_qp_cpu(V, L_f_V, L_g_V,
                        h, L_f_h, L_g_h)

        u_sol = jnp.array([sol.primal[0][:2]]).reshape(-1, 1)
        u_opt = jnp.clip(u_sol, -U_MAX.reshape(-1,1), U_MAX.reshape(-1,1)).flatten()

        u_opt_list.append(u_opt)
        
        x_true = x_true + (dynamics.f(x_true) + dynamics.g(x_true) @ u_opt)*dt

        # Store for plotting
        x_traj.append(x_true.copy())
        u_traj.append(u_opt)
        data["V1"].append(V1)
        data["V2"].append(V2)
        data["CBF"].append(h)

        if reached_goal[0] == True and reached_goal[1] == True:
            end_iter = k
            logs.append(f"Completion time: {t:.3f}")
            break

    goal_switches_list = sorted(
        [(goal_id, k) for k, goal_id in goal_switches.items()],
        key=lambda x: x[1]  # sort by k
    )

    # np.savez(f"barrier_switching_failure_{case}.npz", np.array(x_traj), goal_switches_list, np.array(obstacle), np.array(safe_radius), np.array(goal1), np.array(goal2))

    sim_info(sim_params, logs, save=False)

    goal_colors = {1: "blue", 2: "green"}
    time = np.arange(end_iter+1) * dt
    trimmed_time = time[:len(data["V2"])]

    fig = plt.figure(figsize=(6, 10), constrained_layout=True)
    outer_gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 2], hspace=0.05)

    ax_traj = fig.add_subplot(outer_gs[0])

    inner_gs = outer_gs[1].subgridspec(2, 1, hspace=0.05)
    ax_D = fig.add_subplot(inner_gs[0])
    ax_cos = fig.add_subplot(inner_gs[1], sharex=ax_D)

    plot_trajectory(traj_array=np.array(x_traj), goals=[goal1, goal2],
                           goal_switches=goal_switches_list, obstacle=obstacle,
                           safe_radius=safe_radius, plot_ax=ax_traj)
    plot_angles(d_list, cos_sim_list, trimmed_time, goal_colors,
                            ax_D, ax_cos)

    label_x = -0.1  # tune this until it looks right
    label_y = 0.5

    ax_traj.set_aspect('auto')
    ax_traj.set_title("(a)", fontsize=TEXTSIZE)
    ax_traj.xaxis.label.set_fontsize(TEXTSIZE)
    ax_traj.yaxis.label.set_fontsize(TEXTSIZE)
    ax_traj.yaxis.set_label_coords(label_x - 0.01, label_y)
    ax_traj.tick_params(axis='both', labelsize=TEXTSIZE)
    ax_D.yaxis.set_label_coords(label_x, label_y)
    ax_cos.yaxis.set_label_coords(label_x, label_y)

    plt.rcParams['legend.fontsize'] = TEXTSIZE

    # Annotations
    idx = np.argmin(np.linalg.norm(np.asarray(x_traj)[:, :2] - [-1.0, 2.0], axis=1)); print(f"Closest approach at t = {time[idx]:.4f} s, distance = {np.linalg.norm(np.asarray(x_traj)[idx, :2] - [-1.0, 2.0]):.6f}, point = {np.asarray(x_traj)[idx, :2]}")
    print(idx) # Print where the plot crosses [-1.0, 2.0] (when CLF1 and obstacle gradients should be orthogonal)

    event_colors = ["purple", "cyan", "orange"]

    # --- trajectory plot: explicit (x, y) points ---
    event_points = np.array([
        [-1.4, 1.1],
        [-2.0, 1.901],
        [-1.0,  2.0],
    ])
    event_names = ["Switch 1", "Switch 2", fr"$\nabla V_1 \perp \nabla h$"]

    for (x, y), c, n in zip(event_points, event_colors, event_names):
        ax_traj.plot(x, y, marker="o", markersize=25,
                    markerfacecolor="none", markeredgecolor=c,
                    markeredgewidth=3, linestyle="none", zorder=5, label = n)
        
    handles, labels = ax_traj.get_legend_handles_labels()
    unique = dict(zip(labels, handles))

    safety_handle = Line2D(
            [], [], color="r", linestyle="--"
        )
    
    unique["Safety Boundary"] = safety_handle 

    ax_traj.legend(unique.values(),
                    unique.keys(),
                    loc="lower right",
                    markerscale=0.4)

    # --- time-series plots: look up the value at each time ---
    event_times = [3.0, 7.080, idx*dt]

    D_array = np.array(d_list)
    cos_sim_array = np.array(cos_sim_list)

    for ax, arr in ((ax_D, D_array), (ax_cos, cos_sim_array)):
        n_clfs = arr.shape[1] if arr.ndim > 1 else 1
        for event_idx, (t, c) in enumerate(zip(event_times, event_colors)):
            for j in range(n_clfs):
                val = np.interp(t, trimmed_time, arr[:, j])
                if event_idx != 2:
                    ax.plot(t, val, marker="o", markersize=9,
                            markerfacecolor="none", markeredgecolor=c,
                            markeredgewidth=2, linestyle="none", zorder=5)
                elif j == 0:
                    ax.plot(t, val, marker="o", markersize=9,
                            markerfacecolor="none", markeredgecolor=c,
                            markeredgewidth=2, linestyle="none", zorder=5)
    plt.show()

def plot_angles(d_list, cos_sim_list, trimmed_time, goal_colors, ax_D, ax_cos):

    D_array = np.array(d_list)
    cos_sim_array = np.array(cos_sim_list)

    n_clfs = D_array.shape[1] if D_array.ndim > 1 else 1
    
    clf_ids = list(goal_colors.keys())
    clf_colors = [goal_colors[cid] for cid in clf_ids[:n_clfs]]

    for j in range(n_clfs):
        color = clf_colors[j % len(clf_colors)]
        ax_D.plot(trimmed_time, D_array[:, j], color=color, linewidth=1.8, label=fr"CLF$_{j+1}$")
        ax_cos.plot(trimmed_time, cos_sim_array[:, j], color=color, linewidth=1.8, label=fr"CLF$_{j+1}$")

    ax_D.set_title("(b)", fontsize=TEXTSIZE)
    ax_D.set_xlabel("Time (s)", fontsize=TEXTSIZE)
    ax_D.set_ylabel(r"$\mathcal{D}$ (rad)", fontsize=TEXTSIZE)
    ax_D.tick_params(axis='both', labelsize=TEXTSIZE)
    ax_D.grid(True)
    ax_D.legend(loc="best")

    ax_cos.set_title("(c)", fontsize=TEXTSIZE)
    ax_cos.set_xlabel("Time (s)", fontsize=TEXTSIZE)
    ax_cos.set_ylabel(r"$\phi$ (rad)", fontsize=TEXTSIZE)
    ax_cos.tick_params(axis='both', labelsize=TEXTSIZE)
    ax_cos.grid(True)
    ax_cos.legend(loc="best")

if __name__ == "__main__":
    sim_params = fixed_sim_params()
    sim(sim_params, case = "cos_sim")