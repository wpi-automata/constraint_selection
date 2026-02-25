
from dynamics import SimpleDynamics, DubinsMultCtrlDynamics, DubinsDynamics
import numpy as np
import random
import jax.numpy as jnp

def random_unique_points(min_dist, max_dist, low, high):
    """
    Returns 4 2D points (4x2 np.array) that are unique and separated by min distances.

    Args:
        min_dist (float, optional): Minimum distance between each point pair.
        low (float, optional): Lowest x/y value.
        high (float, optional): Highest x/y value.

    Returns:
        np.array: 4x2 array, each row corresponds to a point.
    """

    while True:
        pts = np.random.uniform(low, high, size=(4, 2)) # x_true, goal1, goal2, obstacle

        # Compute pairwise distances
        diff = (pts[:, np.newaxis, :] - pts[np.newaxis, :, :])
        # diff shape:
        # pts[:, None, :]  has shape (N, 1, D)
        # pts[None, :, :]  has shape (1, N, D)
        # Broadcasting → result has shape (N, N, D)
        # Each entry in diff is now a 2-D vector: 
        # [x_i - x_j,  y_i - y_j]

        diff_squared_sum = (diff**2).sum(axis=2)
        # This squares the coordinate difference and sums them along the row

        d2 = np.sqrt(diff_squared_sum) # Euclidean distance for each point pair
        # Example for N = 4:
        # d2 =
        # [[0,      d01,   d02,   d03],
        #  [d10,      0,   d12,   d13],
        #  [d20,    d21,     0,   d23],
        #  [d30,    d31,   d32,     0]]

        # Only 1st elements of last row (distances from obstacle to all others)
        d_last = d2[-1, :-1]   # exclude diagonal entry

        # Only extract d31 and d32 (distances of obstacle from goal 1 and goal 2)
        d_last_mid = d_last[1:] 

        # x_init, goal1 and goal2 should be min_dist away from obstacle. However, only one of them needs to be "near-enough" the obstacle for a high-conflict scenario:
        valid_min = np.all(d_last >= min_dist)   # all >= min distance
        valid_max = np.any(d_last_mid <= max_dist)   # at least one <= max distance

        if valid_min and valid_max:
            max_hits = d_last[d_last <= max_dist]
            print(max_hits)
            return pts, max_hits

def randomized_sim_params(seed=None):
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    # --- Simulation parameters ---
    dt = 0.1
    N = 1000
    clf_slack_penalty = 1.0
    safe_radius = 0.5
    clf_gain = 10.0
    cbf_gain = 1.0
    U_MAX = 0.1*jnp.array([1.0, 5.0])
    m = len(U_MAX)
    var_dim = m + 1

    dynamics = DubinsDynamics() # SimpleDynamics()

    # --- Thresholds ---
    min_dwell_time_threshold = 4.0
    last_switch_time = 0.0
    cbf_threshold = 0.00025
    clf_completion_threshold = 0.1
    similarity_angle_threshold = 0.1

    pts, conflict = random_unique_points(min_dist=safe_radius, max_dist=0.6, low=-3.0, high=3.0) # This function will automatically use the seed defined above
    init_pos, goal1, goal2, obstacle = pts
    x_true = np.concatenate([init_pos, np.zeros(2)]) # can later change to initialize angle such that it starts of facing the goal
    u_opt = np.zeros(2)

    # --- Pack everything ---
    randomized_params = {
        "dt": dt,
        "N": N,
        "clf_slack_penalty": clf_slack_penalty,
        "safe_radius": safe_radius,
        "clf_gain": clf_gain,
        "cbf_gain": cbf_gain,
        "U_MAX": U_MAX,
        "m": m,
        "var_dim": var_dim,
        "dynamics": dynamics,
        "safe_radius": safe_radius,
        "min_dwell_time_threshold": min_dwell_time_threshold,
        "last_switch_time": last_switch_time,
        "cbf_threshold": cbf_threshold,
        "clf_completion_threshold": clf_completion_threshold,
        "similarity_angle_threshold": similarity_angle_threshold,
        "x_true": x_true,
        "u_opt": u_opt,
        "goal1": goal1,
        "goal2": goal2,
        "obstacle": obstacle,
        "conflict": conflict
    }

    return randomized_params

def fixed_sim_params():
    # --- Simulation parameters ---
    dt = 0.1
    N = 4000
    clf_slack_penalty = 1e6
    safe_radius = 0.5
    clf_gain = 1.0
    cbf_gain = 5.0
    # U_MAX = jnp.array([0.05, 1.0])
    U_MAX = jnp.array([5.0])
    m = len(U_MAX)
    var_dim = m + 1

    dynamics = DubinsDynamics() # DubinsMultCtrlDynamics() # SimpleDynamics()

    # --- Thresholds ---
    min_dwell_time_threshold = 4.0
    last_switch_time = 0.0
    cbf_threshold = 5.0
    clf_completion_threshold = 0.05
    similarity_angle_threshold = 0.1

    # --- Initial and environment states ---
    x_true = np.array([-10.0, -1.0, 0.25, 0.1])
    goal1 = np.array([-1.75, -1.0])
    goal2 = np.array([-0.5,  -1.0])
    obstacle = np.array([-1.0, -1.0])
    u_opt = np.zeros(1)

    # --- Wrap everything ---
    sim_params = {
        "dt": dt,
        "N": N,
        "clf_slack_penalty": clf_slack_penalty,
        "safe_radius": safe_radius,
        "clf_gain": clf_gain,
        "cbf_gain": cbf_gain,
        "U_MAX": U_MAX,
        "m": m,
        "var_dim": var_dim,
        "dynamics": dynamics,
        "min_dwell_time_threshold": min_dwell_time_threshold,
        "last_switch_time": last_switch_time,
        "cbf_threshold": cbf_threshold,
        "clf_completion_threshold": clf_completion_threshold,
        "similarity_angle_threshold": similarity_angle_threshold,
        "x_true": x_true,
        "u_opt": u_opt,
        "goal1": goal1,
        "goal2": goal2,
        "obstacle": obstacle,
    }

    return sim_params