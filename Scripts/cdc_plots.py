import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["axes.labelsize"] = 14   # axis labels
plt.rcParams["xtick.labelsize"] = 14  # x ticks
plt.rcParams["ytick.labelsize"] = 14  # y ticks

def plot_trajectory_on_ax(traj_array, goals, goal_switches, obstacle, safe_radius, ax=None, label_prefix="Trajectory", arrow_style=None):
    import numpy as np
    import matplotlib.pyplot as plt

    if ax is None:
        fig = plt.figure(figsize=(10, 10))
        ax = plt.gca()
    else:
        fig = ax.figure

    goal_colors = {1: "blue", 2: "green"}

    x = traj_array[:, 0]
    y = traj_array[:, 1]

    for i, (goal_id, start_idx) in enumerate(goal_switches):
        color = goal_colors.get(goal_id, "C0")  # fallback color if not in dict

        end_idx = goal_switches[i+1][1] if i+1 < len(goal_switches) else len(x) - 1

        x_seg = x[start_idx:end_idx + 1]
        y_seg = y[start_idx:end_idx + 1]

        # Optional: subsample for plotting if trajectory is long
        POINT_SPACING = 1
        spacing = POINT_SPACING
        while spacing > 1 and len(x_seg[::spacing]) < 2:
            spacing -= 1

        x_sampled = x_seg[::spacing]
        y_sampled = y_seg[::spacing]

        # Scatter plot instead of arrows
        ax.scatter(
            x_sampled, y_sampled,
            c=color,
            s=10,           # marker size
            alpha=0.8,
            label=f"{label_prefix} (Goal {goal_id})"  # optional legend
        )

    for i, goal in enumerate(goals, start=1):
        gx, gy = goal
        color = goal_colors.get(i, "black")

        circle = plt.Circle((gx, gy), 0.2, color=color, fill=False, linewidth=2)
        ax.add_patch(circle)

    # Plot obstacle only once (optional, skip if already plotted)
    ax.scatter(obstacle[0], obstacle[1], c="r", marker="o", s=200)
    circle = plt.Circle(obstacle, safe_radius, color="r", fill=False, linestyle="--")
    ax.add_patch(circle)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid()
    ax.set_aspect('equal', adjustable='box')

    return fig, ax

def load_case(scenario, case_name):
    data = np.load(f"{scenario}_{case_name}.npz", allow_pickle=True)

    traj = data["arr_0"]
    goal_switches = data["arr_1"]
    obstacle = data["arr_2"]
    safe_radius = data["arr_3"].item()  # scalar
    goal1 = data["arr_4"]
    goal2 = data["arr_5"]

    goals = [goal1, goal2]

    return traj, goal_switches, goals, obstacle, safe_radius

def plot_patrol_snapshots(
    traj_array,
    obs_traj,
    goal1,
    goal2,
    goal_switches,
    safe_radius,
    goal_completion_threshold,
    frames=(0, 50, 100, 150),   # frames to show
    goal_colors=None,
    figsize=(16, 4),
):
    import numpy as np
    import matplotlib.pyplot as plt

    if goal_colors is None:
        goal_colors = {1: "blue", 2: "green"}

    X = np.squeeze(np.asarray(traj_array).reshape(len(traj_array), -1))[:, :2]
    O = np.squeeze(np.asarray(obs_traj).reshape(len(obs_traj), -1))[:, :2]

    T = min(len(X), len(O))
    X, O = X[:T], O[:T]

    goal1 = np.asarray(goal1).reshape(-1)[:2]
    goal2 = np.asarray(goal2).reshape(-1)[:2]

    # Goal schedule
    goal_id_per_t = np.zeros(T, dtype=int)
    for i, (gid, start) in enumerate(goal_switches):
        start = int(start)
        end = int(goal_switches[i + 1][1]) if i + 1 < len(goal_switches) else T
        goal_id_per_t[start:min(end, T)] = int(gid)
    goal_id_per_t[goal_id_per_t == 0] = 1

    # Figure with subplots
    fig, axes = plt.subplots(1, len(frames), figsize=figsize)

    all_xy = np.vstack([X, O, goal1[None, :], goal2[None, :]])
    xmin, ymin = np.min(all_xy, axis=0) - safe_radius
    xmax, ymax = np.max(all_xy, axis=0) + safe_radius

    for ax, t in zip(axes, frames):
        t = min(t, T - 1)

        # --- Goals (solid filled circles) ---
        for i, goal in enumerate([goal1, goal2], start=1):
            circle = plt.Circle(
                goal,
                goal_completion_threshold,
                color=goal_colors.get(i, "blue"),
                alpha=0.6,
            )
            ax.add_patch(circle)

        # --- Full trajectory up to t ---
        idx = np.arange(0, t + 1)

        g1_mask = goal_id_per_t[idx] == 1
        g2_mask = goal_id_per_t[idx] == 2

        ax.scatter(X[idx[g1_mask], 0], X[idx[g1_mask], 1],
                   s=10, color=goal_colors.get(1, "blue"))
        ax.scatter(X[idx[g2_mask], 0], X[idx[g2_mask], 1],
                   s=10, color=goal_colors.get(2, "green"))

        # --- Obstacle trajectory ---
        ax.scatter(O[idx, 0], O[idx, 1], s=10, color="red")

        # --- Current agent position ---
        ax.plot(X[t, 0], X[t, 1], "ko", markersize=5)

        # --- Agent safety circle ---
        agent_circle = plt.Circle(
            (X[t, 0], X[t, 1]),
            safe_radius / 2,
            color="black",
            fill=False,
            linestyle="--",
        )
        ax.add_patch(agent_circle)

        # --- Obstacle ---
        obs_circle = plt.Circle(
            (O[t, 0], O[t, 1]),
            safe_radius / 2,
            color="red",
            fill=False,
            linestyle="--",
        )
        ax.add_patch(obs_circle)

        ax.plot(O[t, 0], O[t, 1], "ro", markersize=4)

        # --- Formatting ---
        # ax.set_xlim(xmin, xmax)
        # ax.set_ylim(ymin, ymax)
        ax.set_xlim(-2, 6.5)
        ax.set_ylim(-0.5, 8.5)
        ax.set_aspect("equal")
        ax.grid(True)
        # time_handle = Line2D([], [], linestyle="None", label=f"t = {t}")
        # time_handle.set_color('red')
        # ax.legend(handles=[time_handle], loc="lower right", frameon=True)
        ax.text(0.95, 0.05, f"i = {t}", transform=ax.transAxes, fontsize=16, color='red', ha='right', va='bottom')

    plt.tight_layout()
    return fig, axes


# # --------------------
# # Barrier Function Plots
# # --------------------

# scenario = "barrier_switching_failure"

# traj_barrier, gs_barrier, goals, obstacle, safe_radius = load_case(scenario, "barrier")
# traj_noswitch, gs_noswitch, _, _, _ = load_case(scenario, "no_switch")

# fig_size = (4, 4)

# # First figure: No Switching
# fig1, ax1 = plt.subplots(figsize=fig_size)
# plot_trajectory_on_ax(
#     traj_noswitch, goals, gs_noswitch,
#     obstacle, safe_radius,
#     ax=ax1,
#     label_prefix="No Switching",
#     arrow_style={"width": 0.004, "alpha": 1.0, "scale": 1.0}
# )

# handles, labels = ax1.get_legend_handles_labels()
# unique = dict(zip(labels, handles))
# plt.tight_layout()

# # Second figure: Switching
# fig2, ax2 = plt.subplots(figsize=fig_size)
# plot_trajectory_on_ax(
#     traj_barrier, goals, gs_barrier,
#     obstacle, safe_radius,
#     ax=ax2,
#     label_prefix="Switching",
#     arrow_style={"width": 0.004, "alpha": 0.7, "scale": 0.25}
# )

# handles, labels = ax2.get_legend_handles_labels()
# unique = dict(zip(labels, handles))

# plt.tight_layout()
# # plt.show()

# # Path relative to the script
# save_dir = os.path.join(os.path.dirname(__file__), "CDC_Plots", "barrier_switching")
# os.makedirs(save_dir, exist_ok=True)  # creates directories if they don't exist

# # Save fig1
# fig1_path = os.path.join(save_dir, f"{scenario}_no_switch.png")
# fig1.savefig(fig1_path, dpi=300, bbox_inches='tight')

# # Save fig2
# fig2_path = os.path.join(save_dir, f"{scenario}_switch.png")
# fig2.savefig(fig2_path, dpi=300, bbox_inches='tight')


# --- Load both cases ---
x_ns, gs_ns, goals_ns, o_ns, r_ns = load_case("patrolling", "no_switch")
g1_ns = goals_ns[0]
g2_ns = goals_ns[1]

x_cs, gs_cs, goals_cs, o_cs, r_cs = load_case("patrolling", "cos_sim")
g1_cs = goals_cs[0]
g2_cs = goals_cs[1]

# --- Plot snapshots ---
fig1, _ = plot_patrol_snapshots(
    traj_array=x_ns,
    obs_traj=o_ns,
    goal1=g1_ns,
    goal2=g2_ns,
    goal_switches=gs_ns,
    safe_radius=r_ns,
    goal_completion_threshold=0.1,   # adjust if needed
    frames=(80, 167, 250, 286),
)

fig2, _ = plot_patrol_snapshots(
    traj_array=x_cs,
    obs_traj=o_cs,
    goal1=g1_cs,
    goal2=g2_cs,
    goal_switches=gs_cs,
    safe_radius=r_cs,
    goal_completion_threshold=0.1,
    frames=(30, 118, 147, 221),
)

plt.show()