import os
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Dict, Any
from pprint import pprint

@dataclass
class ExperimentData:
    x_traj: np.ndarray
    goal1: np.ndarray
    goal2: np.ndarray
    goal_switches: List
    obstacle: np.ndarray
    safe_radius: float
    end_iter: int
    dt: float
    L_f_V_list: List
    L_g_V_list: List
    L_f_h_list: List
    L_g_h_list: List
    v_x_list: List
    v_y_list: List
    data: Dict[str, Any]
    u_opt_list: List
    grad_h_list: List
    grad_V_list: List
    g_list: List
    D_list: List

def generate_plots(exp, logs, sim_params, save=False, output_dir=None):

    x_traj         = exp.x_traj
    goal1          = exp.goal1
    goal2          = exp.goal2
    goal_switches  = exp.goal_switches
    obstacle       = exp.obstacle
    safe_radius    = exp.safe_radius
    end_iter       = exp.end_iter
    dt             = exp.dt
    L_f_V_list     = exp.L_f_V_list
    L_g_V_list     = exp.L_g_V_list
    L_f_h_list     = exp.L_f_h_list
    L_g_h_list     = exp.L_g_h_list
    v_x_list       = exp.v_x_list
    v_y_list       = exp.v_y_list
    data           = exp.data
    u_opt_list     = exp.u_opt_list
    grad_h_list    = exp.grad_h_list
    grad_V_list    = exp.grad_V_list
    g_list         = exp.g_list
    D_list         = exp.D_list

    # Convert to numpy arrays
    x_traj = np.array(x_traj)

    # --- FIRST FIGURE: Trajectory and controls ---

    fig, axs = plt.subplots(2, 1, figsize=(18, 18))
    ax1, ax2 = axs.flatten()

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

        POINT_SPACING = 1 # How many points to skip in trajectory for plotting

        # dynamic spacing (This ensures the quiver trajectory doesn't contain any missing elements (gaps))
        spacing = POINT_SPACING
        while spacing > 1 and len(x_seg[::spacing]) < 2:
            spacing -= 1

        # Now safely sample
        x_sampled = x_seg[::spacing]
        y_sampled = y_seg[::spacing]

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
                width = 0.0025,
                label=f"Trajectory (Goal {goal_id})")

    # Plot safety information
    ax1.scatter(obstacle[0], obstacle[1], c="r", marker="o", s=200, label="Obstacle")
    circle = plt.Circle(obstacle, safe_radius, color="r", fill=False, linestyle="--")
    ax1.add_patch(circle)

    # --- Clean legend to remove duplicates ---
    handles, labels = ax1.get_legend_handles_labels()
    unique = dict(zip(labels, handles))

    # Move legend outside right edge
    ax1.legend(
        unique.values(), unique.keys(),
        loc="lower right"
    )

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
    ax2.legend(loc="best")
    ax2.grid()

    # # --- Subplot 3: v_x, v_y, and 2-norm ---
    # v_x = np.array(v_x_list)
    # v_y = np.array(v_y_list)
    # v_norm = np.sqrt(v_x**2 + v_y**2)

    # ax3.plot(time, v_x, label="v_x")
    # ax3.plot(time, v_y, label="v_y")
    # ax3.plot(time, v_norm, label="‖v‖₂", linestyle="--", linewidth=2)

    # ax3.set_xlabel("Time step")
    # ax3.set_ylabel("Velocity")
    # ax3.set_title("Velocity Components and 2-Norm")
    # ax3.legend(loc="best")
    # ax3.grid()

    fig.suptitle("System Trajectory and Control Values")

    # --- SECOND FIGURE: g, grad_V, and D over time ---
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
    ax_gradh.legend(loc="best")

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
    ax_gradV.legend(loc="best")

    # --- Plot D_list (scalar) ---
    n_clfs = D_array.shape[1] if D_array.ndim > 1 else 1

    clf_ids = list(goal_colors.keys())
    clf_colors = [goal_colors[cid] for cid in clf_ids[:n_clfs]]

    for j in range(n_clfs):
        color = clf_colors[j % len(clf_colors)]
        ax_D.plot(time, D_array[:, j], color=color, linewidth=1.8, label=f"D({j+1})")

    ax_D.set_title("Similarity angle per CLF over time")
    ax_D.set_xlabel("Time (s)")
    ax_D.set_ylabel("θ (rad)")
    ax_D.grid(True)
    ax_D.legend(loc="best")

    # Optional: remove global legend since each subplot now has its own
    fig_gv.suptitle("∇h(x), ∇V(x), and θ over Time (Color-Coded by Active CLF)")

    ### Third Figure

    u_opt_array = np.array(u_opt_list)  # shape: (N, 2)

    # Create one figure with 2 rows, 1 column
    fig_u, (ax_v, ax_th) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # # --- Subplot 1: v ---
    # ax_v.plot(time, u_opt_array[:, 0], label="v")
    # ax_v.set_ylabel("v")
    # ax_v.set_title("Linear velocity over time")
    # ax_v.legend(loc="best")
    # ax_v.grid(True)

    # --- Subplot 2: theta ---
    ax_th.plot(time, u_opt_array[:, 0], label=r"$\theta$")
    ax_th.set_xlabel("Time (s)")
    ax_th.set_ylabel(r"$\theta$")
    ax_th.set_title("Angular velocity over time")
    ax_th.legend(loc="best")
    ax_th.grid(True)

    plt.tight_layout()
    
    if save:
        # --- Ensure "Results" folder exists in current directory ---
        if output_dir is None:
            output_dir = os.path.join(os.getcwd(), "Results")
            os.makedirs(output_dir, exist_ok=True)

        fig.savefig(os.path.join(output_dir, "trajectory_metrics.png"), dpi=300)
        fig_gv.savefig(os.path.join(output_dir, "gradients_D.png"), dpi=300)
        plt.close(fig); plt.close(fig_gv)

        with open(f"{output_dir}/sim_params.txt", "w") as f:
            pprint(sim_params, stream=f, width=100, sort_dicts=False)
        
        with open(f"{output_dir}/sim_log.txt", "w") as f:
            f.write("\n".join(logs))

        print(f"\n Saved results to {output_dir}")
    else:
        print("\n=== Sim Params ===")
        pprint(sim_params, width=100, sort_dicts=False)

        print("\n=== Simulation Log ===")
        print("\n".join(logs))

        plt.show()
