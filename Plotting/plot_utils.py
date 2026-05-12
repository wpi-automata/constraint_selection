import os
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from pprint import pprint
import matplotlib.patches as mpatches

from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.widgets import Button, Slider

from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D

from tqdm import tqdm

import tkinter as tk
from tkinter import filedialog

@dataclass
class ExperimentData:
    state_traj: np.ndarray
    goal1: np.ndarray
    goal2: np.ndarray
    goal_switches: List
    obstacle: np.ndarray
    safe_radius: float
    end_iter: int
    dt: float

    # Optional analysis outputs
    L_f_V_list: Optional[List] = None
    L_g_V_list: Optional[List] = None
    L_f_h_list: Optional[List] = None
    L_g_h_list: Optional[List] = None
    v_x_list: Optional[List] = None
    v_y_list: Optional[List] = None
    data: Optional[Dict[str, Any]] = None
    u_opt_list: Optional[List] = None
    grad_h_list: Optional[List] = None
    grad_V_list: Optional[List] = None
    g_list: Optional[List] = None
    D_list: Optional[List] = None

    locs: Dict[str, np.ndarray] = None

def plot_trajectory(traj_array, goals, goal_switches, obstacle, safe_radius):

    fig = plt.figure(figsize=(10, 10))
    ax = plt.gca()   # single axes
    
    goal_colors = {1: "blue", 2: "green"}

    # Plot goals
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=list(goal_colors.values()))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]  # default color cycle

    for i, goal in enumerate(goals, start=1):
        gx, gy = goal
        color = colors[(i - 1) % len(colors)]  # cycle through preset colors

        # Circle + number
        circle = plt.Circle((gx, gy), 0.1, color=color, fill=False, linewidth=2)
        ax.add_patch(circle)
        ax.text(gx, gy, str(i), color="black", fontsize=10,
                ha="center", va="center", weight="bold")

    x = traj_array[:, 0]
    y = traj_array[:, 1]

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

        ax.quiver(
                x_quiver, y_quiver,
                x_diff, y_diff,
                angles='xy', scale_units='xy',
                scale=1.0, color=color,
                #    width=0.01, headwidth=6, headlength=10, headaxislength=12,
                width = 0.0025,
                label=f"Trajectory (Goal {goal_id})")

    # Plot safety information
    ax.scatter(obstacle[0], obstacle[1], c="r", marker="o", s=200, label="Obstacle")
    circle = plt.Circle(obstacle, safe_radius, color="r", fill=False, linestyle="--")
    ax.add_patch(circle)

    # --- Clean legend to remove duplicates ---
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))

    # Move legend outside right edge
    ax.legend(
        unique.values(), unique.keys(),
        loc="lower right"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("System Trajectory")
    ax.grid()
    ax.axis('equal')

    return fig

def plot_controls(trimmed_time, V1_array, V2_array, CBF_array, goal_colors, u_opt_list, agent_id = None):

    fig, axs = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    ax1, ax2 = axs.flatten()

    # --- Subplot 1: values over time ---
    ax1.plot(trimmed_time, V1_array, label="V1", color=goal_colors[1])
    ax1.plot(trimmed_time, V2_array, label="V2", color=goal_colors[2])
    ax1.plot(trimmed_time, CBF_array, label="CBF", color="red")

    ax1.set_xlabel("Time step")
    ax1.set_ylabel("Value")
    ax1.set_title("V1, V2, and CBF vs Time")
    ax1.legend(loc="best")
    ax1.grid()

    # --- Subplot 2: u_opt ---
    u_opt_array = np.array(u_opt_list)  # shape: (N, 2)

    ax2.plot(trimmed_time, u_opt_array[:, 1], label="yaw_rate")
    ax2.plot(trimmed_time, u_opt_array[:, 0], label="acc")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Control input")
    ax2.set_title("Optimal control inputs over time")
    ax2.legend(loc="best")
    ax2.grid(True)

    if agent_id is None:
        fig.suptitle("Control Values")
    else:
        fig.suptitle(f"Control Values (Agent {agent_id})")

    return fig

def plot_controls_multi(trimmed_time, V_list_dict, CBF_list_dict, goal_colors, agent_colors, u_opt_list, agent = None):
    fig, axs = plt.subplots(2, 1, figsize=(10, 10))
    ax1, ax2 = axs.flatten()

    for goal_id, V_arr in V_list_dict.items():
        ax1.plot(trimmed_time, V_arr, label= f"V_{goal_id}", color=goal_colors[goal_id])

    for CBF_id, data in CBF_list_dict.items():
        ax1.plot(trimmed_time, data["h_list"], label=f"CBF {CBF_id}", color=agent_colors[CBF_id])

    ax1.set_xlabel("Time step")
    ax1.set_ylabel("Value")
    ax1.set_title("V1, V2, and CBF vs Time")
    ax1.legend(loc="best")
    ax1.grid()

    # --- Subplot 2: u_opt ---
    u_opt_array = np.array(u_opt_list)  # shape: (N, 2)

    for i in range(u_opt_array.shape[1]):
        ax2.plot(trimmed_time, u_opt_array[:, i], label=f"u_{i+1}")

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Control input")
    ax2.set_title("Optimal control inputs over time")
    ax2.legend(loc="best")
    ax2.grid(True)

    if agent is None:
        fig.suptitle("Control Values")
    else:
        fig.suptitle(f"Control Values (Agent {agent.id})")

    return fig

def plot_gradients_D(grad_V_list, grad_h_list, D_list, trimmed_time, goal_switches, goal_colors, agent = None):
    
    grad_V_array = np.array(grad_V_list)
    D_array = np.array(D_list)  # scalar list → 1D array

    # Create 3 vertically stacked plots
    fig_gv, axs_gv = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    ax_gradh, ax_gradV, ax_D = axs_gv

    grad_h_array = np.array(grad_h_list)

    # # --- Plot ∇h(x) components ---
    for i, (goal_id, start_idx) in enumerate(goal_switches):
        color = goal_colors.get(goal_id, "gray")
        end_idx = goal_switches[i + 1][1] if i + 1 < len(goal_switches) else len(trimmed_time) - 1
        t_seg = trimmed_time[start_idx:end_idx + 1]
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
        end_idx = goal_switches[i + 1][1] if i + 1 < len(goal_switches) else len(trimmed_time) - 1
        t_seg = trimmed_time[start_idx:end_idx + 1]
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
        ax_D.plot(trimmed_time, D_array[:, j], color=color, linewidth=1.8, label=f"D({j+1})")

    ax_D.set_title("Cos similarity angle per CLF over time")
    ax_D.set_xlabel("Time (s)")
    ax_D.set_ylabel("θ (rad)")
    ax_D.grid(True)
    ax_D.legend(loc="best")

    if agent is None:
        fig_gv.suptitle("∇h(x), ∇V(x), and cos sim")
    else:
        fig_gv.suptitle(f"∇h(x), ∇V(x), and cos sim (Agent {agent.id})")

    return fig_gv

def plot_gradients_D_multi(grad_V_list, CBF_list_dict, cos_sim_dict, trimmed_time, goal_switches, goal_colors, agent_colors, agent = None):
    
    grad_V_array = np.array(grad_V_list)

    # Create 3 vertically stacked plots
    fig_gv, axs_gv = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    ax_gradh, ax_gradV, ax_D = axs_gv

    for CBF_id, data in CBF_list_dict.items():
        ax_gradh.plot(trimmed_time, data["grad_h_list"][:, 0], linestyle="-", label=f"CBF {CBF_id} | ∂h/∂x", color=agent_colors[CBF_id])
        ax_gradh.plot(trimmed_time, data["grad_h_list"][:, 1], linestyle="--", label=f"CBF {CBF_id} | ∂h/∂y", color=agent_colors[CBF_id])

    ax_gradh.set_title("Gradient of h over time")
    ax_gradh.set_ylabel("∇h components")
    ax_gradh.grid(True)
    ax_gradh.legend(loc="best")

    seen = set()
    # --- Plot ∇V(x) components ---
    for i, (goal_id, start_idx) in enumerate(goal_switches):
        color = goal_colors.get(goal_id, "gray")
        end_idx = goal_switches[i + 1][1] if i + 1 < len(goal_switches) else len(trimmed_time) - 1
        t_seg = trimmed_time[start_idx:end_idx + 1]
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

    for key, arr in cos_sim_dict.items():
        ax_D.plot(trimmed_time, arr, linewidth=1.8, label=key)

    ax_D.set_title("Cos similarity angle per CLF over time")
    ax_D.set_xlabel("Time (s)")
    ax_D.set_ylabel("θ (rad)")
    ax_D.grid(True)
    ax_D.legend(loc="best")

    if agent is None:
        fig_gv.suptitle("∇h(x), ∇V(x), and cos sim")
    else:
        fig_gv.suptitle(f"∇h(x), ∇V(x), and cos sim (Agent {agent.id})")

    return fig_gv

def plot_velocity_heading(traj_array, dt):
    velocity = traj_array[:, 2]
    heading  = traj_array[:, 3]
    steps    = np.arange(len(velocity))*dt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    ax1.plot(steps, velocity, color="steelblue", linewidth=1.5, label="Velocity")
    ax1.set_ylabel("Velocity (m/s)")
    ax1.set_title("Velocity over Time")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2.plot(steps, heading, color="darkorange", linewidth=1.5, label="Heading")
    ax2.set_ylabel("Heading (°)")
    ax2.set_xlabel("Time Step")
    ax2.set_title("Heading over Time")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig
    
def generate_plots(exp, save=False, output_dir=None, plot=['traj', 'controls', 'gradients_D', 'velocities']):
    state_array    = exp.state_traj
    goal1          = exp.goal1
    goal2          = exp.goal2
    goal_switches  = exp.goal_switches
    obstacle       = exp.obstacle
    safe_radius    = exp.safe_radius
    end_iter       = exp.end_iter
    dt             = exp.dt
    data           = exp.data
    u_opt_list     = exp.u_opt_list
    grad_h_list    = exp.grad_h_list
    grad_V_list    = exp.grad_V_list
    D_list         = exp.D_list

    traj_array = state_array[:, :2]

    goals = [goal1, goal2]
    goal_colors = {1: "blue", 2: "green"}

    fig1 = None
    fig2 = None
    fig3 = None
    fig4 = None

    time = np.arange(end_iter+1) * dt
    trimmed_time = time[:len(data["V2"])]

    if 'traj' in plot:
        fig1 = plot_trajectory(traj_array, goals, goal_switches, obstacle, safe_radius)
    if 'controls' in plot:
        V1_array = data["V1"]
        V2_array = data["V2"]
        CBF_array = data["CBF"]
        fig2 = plot_controls(trimmed_time, V1_array, V2_array, CBF_array, goal_colors, u_opt_list)
    if 'gradients_D' in plot:
        fig3 = plot_gradients_D(grad_V_list, grad_h_list, D_list, trimmed_time, goal_switches, goal_colors)
    if 'velocities' in plot:
        fig4 = plot_velocity_heading(state_array, dt)
    
    if save:

        if output_dir is None:
            output_dir = os.path.join(os.getcwd(), "Results")
            os.makedirs(output_dir, exist_ok=True)


        for fig, plot_name in [(fig1, "traj"), (fig2, 'controls'), (fig3, 'gradients_D'), (fig4, 'velocities')]:
            if fig is not None:
                fig.savefig(os.path.join(output_dir, f"{plot_name}.png"), dpi=300)
                plt.close(fig)

        print(f"\n Saved figures to {output_dir}")
    else:
        plt.show()


def plot_pickup_dropoff_trajectory(exp_data):
    fig, ax = plt.subplots(figsize=(8, 8))
    
    locs = exp_data.locs
    traj = exp_data.state_traj
    
    # Plot full trajectory
    ax.plot(traj[:, 0], traj[:, 1], color='steelblue', linewidth=2)
    
    # Plot pickup and dropoff locations
    for label, loc in locs.items():
        if label.startswith('p'):
            ax.scatter(*loc, marker='^', s=150, color='green', zorder=5)
            ax.annotate(label, loc, textcoords="offset points", xytext=(5, 5))
        else:
            ax.scatter(*loc, marker='s', s=150, color='red', zorder=5)
            ax.annotate(label, loc, textcoords="offset points", xytext=(5, 5))
    
    # Start point
    ax.scatter(*traj[0], marker='o', s=100, color='black', zorder=6)
    
    # Legend
    pickup_marker = mpatches.Patch(color='green', label='Pickup')
    dropoff_marker = mpatches.Patch(color='red', label='Dropoff')
    start_marker = mpatches.Patch(color='black', label='Start')
    ax.legend(handles=[pickup_marker, dropoff_marker, start_marker])
    
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('System Trajectory')
    ax.set_aspect('equal')
    ax.grid(True)
    plt.tight_layout()
    plt.show()

def generate_multi_agent_plots(agent_list, sim_data, goals, save=False, output_dir=None):

    figs = {}

    goal_colors = make_colors(list(range(1, len(goals)+1)), "Set2")

    for agent in agent_list:
        trimmed_time = np.arange(agent.completion_iter+1) * agent.dt
        u_list = np.asarray(sim_data[agent.id]["u_list"][0:agent.completion_iter+1])
        grad_V_list = np.asarray(sim_data[agent.id]["grad_V_list"][0:agent.completion_iter+1])

        for goal_id, V_list in sim_data[agent.id]["V_list_dict"].items():
            sim_data[agent.id]["V_list_dict"][goal_id] = np.asarray(V_list[0:agent.completion_iter+1])

        for data in sim_data[agent.id]["CBF_data_dict"].values():
            data["h_list"] = np.asarray(data["h_list"][0:agent.completion_iter+1])
            data["grad_h_list"] = np.asarray(data["grad_h_list"][0:agent.completion_iter+1])

        agent_colors = make_colors(list(range(0, len(agent_list))), "Set1")

        goal_switches_list = sorted(
            [(goal_id, k) for k, goal_id in agent.goal_switches.items()],
            key=lambda x: x[1]  # sort by k
        )

        for key, value in sim_data[agent.id]["cos_sim_dict"].items():
            sim_data[agent.id]["cos_sim_dict"][key] = np.asarray(value)

        figs[agent.id] = {}
        figs[agent.id]["controls"] = plot_controls_multi(trimmed_time, sim_data[agent.id]["V_list_dict"], sim_data[agent.id]["CBF_data_dict"], goal_colors, agent_colors, u_list, agent)
        # figs[agent.id]["gradients_d"] = plot_gradients_D_multi(grad_V_list, sim_data[agent.id]["CBF_data_dict"], sim_data[agent.id]["cos_sim_dict"], trimmed_time, goal_switches_list, goal_colors, agent_colors, agent)
    
    if save:

        if output_dir is None:
            output_dir = os.path.join(os.getcwd(), "Results")
            os.makedirs(output_dir, exist_ok=True)

        for agent_id, agent_figs in figs.items():
            for plot_name, fig in agent_figs.items():
                fig.savefig(
                    os.path.join(output_dir, f"agent_{agent_id}_{plot_name}.png"),
                    dpi=300,
                )
                plt.close(fig)

        print(f"\n Saved figures to {output_dir}")
    else:
        plt.show()

def sim_info(sim_params, sim_logs, save=False, output_dir=None):
    if save:
        if output_dir is None:
            output_dir = os.path.join(os.getcwd(), "Results")
            os.makedirs(output_dir, exist_ok=True)
        
        with open(f"{output_dir}/sim_params.txt", "w") as f:
            pprint(sim_params, stream=f, width=100, sort_dicts=False)
        
        with open(f"{output_dir}/sim_log.txt", "w") as f:
            f.write("\n".join(sim_logs))

        print(f"\n Saved sim_info to {output_dir}")
        
    else:
        print("\n=== Sim Params ===")
        pprint(sim_params, width=100, sort_dicts=False)

        print("\n=== Simulation Log ===")
        print("\n".join(sim_logs))

def animate(anim, save_name, save=False, output_dir = None):
    if save:
        def anim_save_progress(desc="Saving animation"):
            pbar = {"obj": None}  # mutable holder

            def progress(i, n):
                if pbar["obj"] is None:
                    pbar["obj"] = tqdm(total=n, desc=desc, unit="frame")
                pbar["obj"].update(1)
                if i + 1 == n:
                    pbar["obj"].close()

            return progress
        
        if output_dir is None:
            output_dir = os.path.join(os.getcwd(), "Results")
            os.makedirs(output_dir, exist_ok=True)

        writer = FFMpegWriter(
                                fps=30,
                                extra_args=['-vcodec', 'libx264', '-crf', '23']
                            )

        anim.save(
            f"{output_dir}/{save_name}.mp4",
            dpi=80,
            writer=writer,
            progress_callback=anim_save_progress(),
        )

        print(f"Saved animation to: {output_dir}")

    else:
        plt.show()

def animate_patrol(
    traj_array,
    obs_traj,
    goal1,
    goal2,
    goal_switches,
    safe_radius,
    case,
    goal_completion_threshold,
    goal_colors=None,
    interval_ms=30,
    trail=True,
    trail_length=80,
    figsize=(7, 7),
):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Slider, Button
    import matplotlib.colors as mcolors
    import tkinter as tk
    from tkinter import filedialog
    import os

    if goal_colors is None:
        goal_colors = {1: "blue", 2: "green"}

    X = np.squeeze(np.asarray(traj_array).reshape(len(traj_array), -1))[:, :2]
    O = np.squeeze(np.asarray(obs_traj).reshape(len(obs_traj), -1))[:, :2]

    T = min(len(X), len(O))
    X, O = X[:T], O[:T]

    goal1 = np.asarray(goal1).reshape(-1)[:2]
    goal2 = np.asarray(goal2).reshape(-1)[:2]

    goal_id_per_t = np.zeros(T, dtype=int)
    for i, (gid, start) in enumerate(goal_switches):
        start = int(start)
        end = int(goal_switches[i + 1][1]) if i + 1 < len(goal_switches) else T
        goal_id_per_t[start:min(end, T)] = int(gid)
    goal_id_per_t[goal_id_per_t == 0] = 1

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(bottom=0.22)

    # Draw goal circles (solid filled)
    goals = [goal1, goal2]
    for i, goal in enumerate(goals, start=1):
        gx, gy = goal
        color = goal_colors.get(i, "blue")
        circle = plt.Circle((gx, gy), goal_completion_threshold, color=color, fill=True, alpha=0.6)
        ax.add_patch(circle)

    # Agent
    x_dot, = ax.plot([], [], marker="o", markersize=5, linestyle="None", color="black", label="Agent")
    a1_circle = plt.Circle((0, 0), safe_radius / 2, color="black", fill=False, linestyle="--")
    ax.add_patch(a1_circle)

    # Obstacle
    obs_circle = plt.Circle((O[0, 0], O[0, 1]), safe_radius / 2, color="r", fill=False, linestyle="--")
    ax.add_patch(obs_circle)
    obs_dot, = ax.plot([], [], marker="o", markersize=4, linestyle="None", color="r", label="Obstacle")

    # Obstacle trail
    obs_trail = ax.scatter([], [], s=10, color="red")

    all_xy = np.vstack([X, O, goal1[None, :], goal2[None, :]])
    xmin, ymin = np.min(all_xy, axis=0) - safe_radius
    xmax, ymax = np.max(all_xy, axis=0) + safe_radius
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.legend(loc="lower right", borderaxespad=0.0)

    iter_text = ax.text(
        0.02, 0.97, "iteration: 0",
        transform=ax.transAxes, fontsize=10, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7, edgecolor="gray"),
    )

    state = {"t": 0, "playing": True, "_slider_updating": False}

    def _make_alphas(idx):
        n = len(idx)
        if n == 0:
            return np.ones(0)
        if not trail:
            return np.ones(n)
        ages = np.arange(n)
        alphas = (ages / max(n - 1, 1)) ** 1.5
        return np.clip(alphas, 0.05, 1.0)

    def _update_scatter(scat, pts, alphas, base_color):
        if len(pts) == 0:
            scat.set_offsets(np.empty((0, 2)))
            return
        r, g, b, _ = mcolors.to_rgba(base_color)
        rgba = np.tile([r, g, b, 1.0], (len(pts), 1))
        rgba[:, 3] = alphas
        scat.set_offsets(pts)
        scat.set_facecolors(rgba)
        scat.set_edgecolors(rgba)

    def draw_frame(t):
        if trail:
            start = max(0, t + 1 - trail_length)
            idx = np.arange(start, t + 1)
        else:
            idx = np.arange(0, t + 1)  # keep all previous points visible

        alphas = _make_alphas(idx)

        # Goal trails
        g1_mask = goal_id_per_t[idx] == 1
        g2_mask = goal_id_per_t[idx] == 2

        _update_scatter(scat_g1, X[idx[g1_mask]], alphas[g1_mask], goal_colors.get(1, "blue"))
        _update_scatter(scat_g2, X[idx[g2_mask]], alphas[g2_mask], goal_colors.get(2, "green"))

        # Obstacle trail update
        _update_scatter(obs_trail, O[idx], alphas, "red")

        x_dot.set_data([X[t, 0]], [X[t, 1]])
        a1_circle.center = (X[t, 0], X[t, 1])

        obs_dot.set_data([O[t, 0]], [O[t, 1]])
        obs_circle.center = (O[t, 0], O[t, 1])

        iter_text.set_text(f"iteration: {t}")

        state["_slider_updating"] = True
        slider.set_val(t)
        state["_slider_updating"] = False

        return scat_g1, scat_g2, x_dot, obs_dot, obs_trail, a1_circle, obs_circle, iter_text

    def init():
        state["t"] = 0
        scat_g1.set_offsets(np.empty((0, 2)))
        scat_g2.set_offsets(np.empty((0, 2)))
        obs_trail.set_offsets(np.empty((0, 2)))
        x_dot.set_data([], [])
        obs_dot.set_data([], [])
        obs_circle.center = (O[0, 0], O[0, 1])
        iter_text.set_text("iteration: 0")
        return scat_g1, scat_g2, x_dot, obs_dot, obs_trail, obs_circle, iter_text

    # Setup goal scatters
    scat_g1 = ax.scatter([], [], s=12, color=goal_colors.get(1, "blue"))
    scat_g2 = ax.scatter([], [], s=12, color=goal_colors.get(2, "green"))

    def update(_):
        if state["playing"]:
            if state["t"] < T - 1:
                state["t"] += 1
            else:
                state["playing"] = False
                btn_play.label.set_text("Play")
        return draw_frame(state["t"])

    anim = FuncAnimation(fig, update, init_func=init, frames=None,
                         save_count=T, interval=interval_ms, repeat=True)

    # Slider
    ax_slider = fig.add_axes([0.10, 0.03, 0.82, 0.03])
    slider = Slider(ax_slider, "", 0, T - 1, valinit=0, valstep=1, color="steelblue")
    slider.valtext.set_visible(False)

    def on_slider_changed(val):
        if state["_slider_updating"]:
            return
        state["t"] = int(slider.val)
        state["playing"] = False
        btn_play.label.set_text("Play")
        draw_frame(state["t"])
        fig.canvas.draw_idle()

    slider.on_changed(on_slider_changed)

    # Buttons
    ax_play  = fig.add_axes([0.10, 0.08, 0.12, 0.05])
    ax_reset = fig.add_axes([0.26, 0.08, 0.12, 0.05])
    ax_save  = fig.add_axes([0.42, 0.08, 0.16, 0.05])

    btn_play  = Button(ax_play,  "Pause")
    btn_replay = Button(ax_reset, "Replay")
    btn_save  = Button(ax_save,  "Save Frame")

    def on_play(_event):
        if not state["playing"] and state["t"] >= T - 1:
            state["t"] = 0
        state["playing"] = not state["playing"]
        btn_play.label.set_text("Pause" if state["playing"] else "Play")
        fig.canvas.draw_idle()

    def on_replay(_event):
        state["t"] = 0
        state["playing"] = True
        btn_play.label.set_text("Pause")
        draw_frame(0)
        fig.canvas.draw_idle()

    def on_save(_event):
        state["playing"] = False
        btn_play.label.set_text("Play")

        root = tk.Tk()
        root.withdraw()
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
            initialfile=f"patrolling_{case}_frame_{state['t']}.png",
            initialdir=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )
        root.destroy()

        if path:
            for widget_ax in [ax_slider, ax_play, ax_reset, ax_save]:
                widget_ax.set_visible(False)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            for widget_ax in [ax_slider, ax_play, ax_reset, ax_save]:
                widget_ax.set_visible(True)
            fig.canvas.draw_idle()
            print(f"Saved frame {state['t']} → {path}")

    btn_play.on_clicked(on_play)
    btn_replay.on_clicked(on_replay)
    btn_save.on_clicked(on_save)

    return fig, ax, anim

def animate_competing_agents(
    x_traj,
    agent2_traj,
    goal1,
    goal2,
    goal_switches,
    safe_radius,
    case,
    goal_completion_threshold=0.1,
    goal_colors=None,
    interval_ms=30,
    trail=True,
    trail_length=80,
    figsize=(7, 7),
):
    if goal_colors is None:
        goal_colors = {1: "blue", 2: "green"}

    X1 = np.squeeze(np.asarray(x_traj).reshape(len(x_traj), -1))[:, :2]
    X2 = np.squeeze(np.asarray(agent2_traj).reshape(len(agent2_traj), -1))[:, :2]

    T = min(len(X1), len(X2))
    X1, X2 = X1[:T], X2[:T]

    goal1 = np.asarray(goal1).reshape(-1)[:2]
    goal2 = np.asarray(goal2).reshape(-1)[:2]

    goal_id_per_t = np.zeros(T, dtype=int)
    for i, (gid, start) in enumerate(goal_switches):
        start = int(start)
        end = int(goal_switches[i + 1][1]) if i + 1 < len(goal_switches) else T
        goal_id_per_t[start:min(end, T)] = int(gid)
    goal_id_per_t[goal_id_per_t == 0] = 1

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(bottom=0.22)

    goals = [goal1, goal2]
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=list(goal_colors.values()))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, goal in enumerate(goals, start=1):
        gx, gy = goal
        color = colors[(i - 1) % len(colors)]
        circle = plt.Circle((gx, gy), goal_completion_threshold, color=color, fill=False, linewidth=2)
        ax.add_patch(circle)
        ax.text(gx, gy, str(i), color="black", fontsize=10,
                ha="center", va="center", weight="bold")

    scat_g1 = ax.scatter([], [], s=12, color=goal_colors.get(1, "blue"),  label="Goal 1")
    scat_g2 = ax.scatter([], [], s=12, color=goal_colors.get(2, "green"), label="Goal 2")
    a1_dot,  = ax.plot([], [], marker="o", markersize=4, linestyle="None", color="black", label="Agent 1")
    a1_circle = plt.Circle((0, 0), safe_radius / 2, color="black", fill=False, linestyle="--")
    ax.add_patch(a1_circle)

    scat_a2  = ax.scatter([], [], s=12, color="orange")
    a2_dot,  = ax.plot([], [], marker="o", markersize=4, linestyle="None", color="r", label="Agent 2")
    a2_circle = plt.Circle((0, 0), safe_radius / 2, color="r", fill=False, linestyle="--")
    ax.add_patch(a2_circle)

    all_xy = np.vstack([X1, X2, goal1[None, :], goal2[None, :]])
    xmin, ymin = np.min(all_xy, axis=0) - safe_radius
    xmax, ymax = np.max(all_xy, axis=0) + safe_radius
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.legend(loc="lower right", borderaxespad=0.0)

    iter_text = ax.text(
        0.02, 0.97, "iteration: 0",
        transform=ax.transAxes, fontsize=10, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7, edgecolor="gray"),
    )

    state = {"t": 0, "playing": True, "_slider_updating": False}

    def _make_alphas(n):
        if n == 0:
            return np.array([])
        if not trail:
            return np.ones(n)
        ages = np.arange(n)
        alphas = (ages / max(n - 1, 1)) ** 1.5
        return np.clip(alphas, 0.05, 1.0)

    def _update_scatter(scat, pts, alphas, base_color):
        if len(pts) == 0:
            scat.set_offsets(np.empty((0, 2)))
            scat.set_facecolors(np.empty((0, 4)))
            scat.set_edgecolors(np.empty((0, 4)))
            return
        import matplotlib.colors as mcolors
        r, g, b, _ = mcolors.to_rgba(base_color)
        rgba = np.tile([r, g, b, 1.0], (len(pts), 1))
        rgba[:, 3] = alphas
        scat.set_offsets(pts)
        scat.set_facecolors(rgba)
        scat.set_edgecolors(rgba)

    def draw_frame(t):
        if trail:
            start = max(0, t + 1 - trail_length)
            idx = np.arange(start, t + 1)
        else:
            idx = np.array([t])

        alphas = _make_alphas(len(idx))

        g1_mask = goal_id_per_t[idx] == 1
        g2_mask = goal_id_per_t[idx] == 2

        _update_scatter(scat_g1, X1[idx[g1_mask]], alphas[g1_mask], goal_colors.get(1, "blue"))
        _update_scatter(scat_g2, X1[idx[g2_mask]], alphas[g2_mask], goal_colors.get(2, "green"))
        _update_scatter(scat_a2, X2[idx],          alphas,          "orange")

        a1_dot.set_data([X1[t, 0]], [X1[t, 1]])
        a1_circle.center = (X1[t, 0], X1[t, 1])
        a2_dot.set_data([X2[t, 0]], [X2[t, 1]])
        a2_circle.center = (X2[t, 0], X2[t, 1])
        iter_text.set_text(f"iteration: {t}")

        state["_slider_updating"] = True
        slider.set_val(t)
        state["_slider_updating"] = False

        return scat_g1, scat_g2, scat_a2, a1_dot, a2_dot, a1_circle, a2_circle, iter_text

    def init():
        state["t"] = 0
        for scat in (scat_g1, scat_g2, scat_a2):
            scat.set_offsets(np.empty((0, 2)))
            scat.set_facecolors(np.empty((0, 4)))
            scat.set_edgecolors(np.empty((0, 4)))
        a1_dot.set_data([], [])
        a2_dot.set_data([], [])
        iter_text.set_text("iteration: 0")
        return scat_g1, scat_g2, scat_a2, a1_dot, a2_dot, iter_text

    def update(_):
        if state["playing"]:
            if state["t"] < 0:
                state["t"] = 0
            else:
                state["t"] = min(state["t"] + 1, T - 1)
        return draw_frame(state["t"])

    anim = FuncAnimation(fig, update, init_func=init, frames=None,
                         save_count=T, interval=interval_ms, repeat=True)

    # --- Seek bar ---
    ax_slider = fig.add_axes([0.12, 0.06, 0.76, 0.03])
    slider = Slider(ax_slider, "", 0, T - 1, valinit=0, valstep=1, color="steelblue")
    slider.valtext.set_visible(False)

    def on_slider_changed(val):
        if state["_slider_updating"]:
            return
        state["t"] = int(slider.val)
        state["playing"] = False
        btn_play.label.set_text("Play")
        draw_frame(state["t"])
        fig.canvas.draw_idle()

    slider.on_changed(on_slider_changed)

    # --- Buttons ---
    ax_play  = fig.add_axes([0.12, 0.01, 0.10, 0.04])
    ax_reset = fig.add_axes([0.24, 0.01, 0.10, 0.04])
    ax_save  = fig.add_axes([0.38, 0.01, 0.14, 0.04])

    btn_play   = Button(ax_play,  "Pause")
    btn_replay = Button(ax_reset, "Replay")
    btn_save   = Button(ax_save,  "Save Frame")

    def on_play(_event):
        if not state["playing"] and state["t"] >= T - 1:
            state["t"] = 0
        state["playing"] = not state["playing"]
        btn_play.label.set_text("Pause" if state["playing"] else "Play")
        fig.canvas.draw_idle()

    def on_reset(_event):
        state["t"] = 0
        state["playing"] = True
        btn_play.label.set_text("Pause")
        draw_frame(0)
        fig.canvas.draw_idle()
        btn_replay.label.set_text("Replay")

    def on_save(_event):
        state["playing"] = False
        btn_play.label.set_text("Play")
        btn_save.label.set_text("Save Frame")
        fig.canvas.draw_idle()

        root = tk.Tk()
        root.withdraw()
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
            initialfile=f"competing_agents_{case}_frame_{state['t']}.png",
            initialdir=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )
        root.destroy()

        if path:
            for widget_ax in [ax_slider, ax_play, ax_reset, ax_save]:
                widget_ax.set_visible(False)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            for widget_ax in [ax_slider, ax_play, ax_reset, ax_save]:
                widget_ax.set_visible(True)
            fig.canvas.draw_idle()
            print(f"Saved frame {state['t']} → {path}")

    btn_play.on_clicked(on_play)
    btn_replay.on_clicked(on_reset)
    btn_save.on_clicked(on_save)

    return fig, ax, anim

def make_colors(goal_ids, color_map_name=None):
    """
    Generate goal colors based on goal_ids

    Args:
        goal_ids (dict[int: str]): Dictionary of color names based on goal ids

    Returns:
        _type_: _description_
    """
    if color_map_name is None:
        cmap = plt.get_cmap("tab10")
    else:
        cmap = plt.get_cmap(color_map_name)

    goal_ids = sorted(goal_ids)
    return {gid: cmap(i % cmap.N) for i, gid in enumerate(goal_ids)}

def animate_multi_agents(
    agent_list,
    goals,
    safe_radius,
    sim_data,
    goal_completion_threshold,
    goal_colors=None,
    agent_colors=None,
    interval_ms=30,
    trail=True,
    figsize=(7, 7),
):
    trajectories = {}

    T = -np.inf    
    
    for agent in agent_list:
        trajectories[agent.id] = np.squeeze(np.asarray(sim_data[agent.id]["traj"]).reshape(len(sim_data[agent.id]["traj"]), -1))[:, :2]
        if agent.completion_iter + 1 > T: # Choose larger T
            T = agent.completion_iter + 1

    # goal id per timestep from goal_switches
    goal_id_per_t = {}
    
    for agent in agent_list:
        goal_id_per_t[agent.id] = {}
        goal_id_per_t[agent.id] = np.zeros(T, dtype=int)

        goal_switches_list = sorted(
            [(goal_id, k) for k, goal_id in agent.goal_switches.items()],
            key=lambda x: x[1]  # sort by k
        )

        for i, (gid, start) in enumerate(goal_switches_list):
            start = int(start)
            end = int(goal_switches_list[i + 1][1]) if i + 1 < len(goal_switches_list) else T
            goal_id_per_t[agent.id][start:min(end, T)] = int(gid)
        goal_id_per_t[agent.id][goal_id_per_t[agent.id] == 0] = 1

    # --- Figure/Axes (leave space at bottom for buttons) ---
    fig, ax = plt.subplots(figsize=figsize)

    # -- Plot Goals -- 
    if goal_colors is None:
        goal_colors = make_colors(list(range(1, len(goals)+1)), "Set2")

    if agent_colors is None:
        agent_colors = make_colors(list(range(0, len(agent_list))), "Set1")
    
    colors = list(goal_colors.values())

    for i, goal in enumerate(goals):
        gx, gy = goal
        color = colors[i]
        circle = plt.Circle((gx, gy), goal_completion_threshold/2.0, color=color, fill=False, linewidth=2)
        ax.add_patch(circle)
        ax.text(gx, gy, str(i+1), color="black", fontsize=10,
                ha="center", va="center", weight="bold")

    artist_list = []

    for agent in agent_list:
        # Goal-based trajectory scatter artist
        # for i, color in enumerate(goal_colors):
        #     artist_list.append(ax.scatter([], [], s=12, color=goal_colors[i+1]))

        for goal_id in agent.goal_dict.keys():
            artist_list.append(ax.scatter([], [], s=12, color=goal_colors[goal_id]))

        dot, = ax.plot([], [], marker="o", markersize=4, linestyle="None", color=agent_colors[agent.id], label=f"Agent {agent.id}") # comma is important, it converts list returned by ax.plot to Line2D object
        circle = plt.Circle((0, 0), safe_radius/2, color=agent_colors[agent.id], fill=False, linestyle="--")
        artist_list.append(dot)
        artist_list.append(circle)

        ax.add_patch(circle)

    # Limits / styling

    goal_xy = np.vstack(goals) 
    traj_xy = np.vstack(list(trajectories.values()))
    all_xy = np.vstack([goal_xy, traj_xy])

    xmin, ymin = all_xy.min(axis=0)
    xmax, ymax = all_xy.max(axis=0)

    ax.set_xlim(xmin - safe_radius, xmax + safe_radius)
    ax.set_ylim(ymin - safe_radius, ymax + safe_radius)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.set_aspect('equal')
    ax.legend(
        loc="lower right",
        borderaxespad=0.0,
    )

    # --- Animation state ---
    state = {"t": 0, "playing": True}

    def init():
        for artist in artist_list:
            if isinstance(artist, PathCollection):
                artist.set_offsets(np.empty((0, 2)))
            elif isinstance(artist, Line2D):
                artist.set_data([], [])
        
        state["t"] = 0

        return artist_list

    def draw_frame(t):
        if trail:
            idx = np.arange(t + 1)
        else:
            idx = np.array([t])

        artist_counter = 0 # Keeps track of which artist to use in artist list, since there are multiple types of artists.

        for agent in agent_list:
            for goal_id in agent.goal_dict.keys():
                goal_indices = idx[goal_id_per_t[agent.id][idx] == goal_id]
                if len(goal_indices) != 0:
                    artist_list[artist_counter].set_offsets(trajectories[agent.id][goal_indices])
                else:
                    artist_list[artist_counter].set_offsets(np.empty((0, 2)))
                artist_counter = artist_counter + 1
            
            # dot
            artist_list[artist_counter].set_data([trajectories[agent.id][t, 0]], [trajectories[agent.id][t, 1]])
            artist_counter = artist_counter + 1

            # circle
            artist_list[artist_counter].center = (trajectories[agent.id][t, 0], trajectories[agent.id][t, 1])
            artist_counter = artist_counter + 1

        return artist_list

    def update(_):
        # "t == -1" means: draw frame 0 next (used by Replay)
        if state["playing"]:
            if state["t"] < 0:
                state["t"] = 0
            else:
                state["t"] = min(state["t"] + 1, T - 1)
        return draw_frame(state["t"])

    anim = FuncAnimation(fig, update, init_func=init, save_count=T, interval=interval_ms)

    # --- Buttons ---
    ax_play = fig.add_axes([0.35, 0.0, 0.12, 0.07])  # [left, bottom, width, height]
    ax_replay = fig.add_axes([0.55, 0.0, 0.12, 0.07])

    btn_play = Button(ax_play, "Pause")
    btn_replay = Button(ax_replay, "Replay")

    def on_play(_event):
        state["playing"] = not state["playing"]
        btn_play.label.set_text("Pause" if state["playing"] else "Play")
        fig.canvas.draw_idle()

    def on_replay(_event):
        state["t"] = -1          # so next update draws frame 0 (not frame 1)
        state["playing"] = True
        btn_play.label.set_text("Pause")

        print("Replay clicked")

        # draw immediately so you see it reset right away
        draw_frame(0)
        fig.canvas.draw_idle()
        btn_replay.label.set_text("Replay")

    btn_play.on_clicked(on_play)
    btn_replay.on_clicked(on_replay)

    return fig, ax, anim
