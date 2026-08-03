
from Core.Dynamics import SimpleDynamics, DubinsDynamics, DubinsMultCtrlDynamics
from Core.controls import *
import numpy as np
import random
import jax.numpy as jnp
from functools import partial

def point_to_line_dist(P, A, B):
    # A, B, P are (2,)
    AB = B - A
    AP = P - A
    cross = abs(AB[0] * AP[1] - AB[1] * AP[0])
    denom = np.linalg.norm(AB)
    return cross / denom if denom > 0 else np.inf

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

        # ---- Perpendicular distance of obs from line-of-site to either goals ----
        P = pts[3]   # obstacle
        x_init  = pts[0]
        goal1   = pts[1]
        goal2   = pts[2]

        # Perpendicular distances
        d_perp_12 = point_to_line_dist(P, x_init, goal1)
        d_perp_13 = point_to_line_dist(P, x_init, goal2)

        # Must be at least min_dist from either lines
        valid_perp = (d_perp_12 <= min_dist) or (d_perp_13 <= min_dist)

        if valid_min and valid_max and valid_perp:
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
    safe_radius = 0.1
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

    pts, conflict = random_unique_points(min_dist=safe_radius, max_dist=0.2, low=-3.0, high=3.0) # This function will automatically use the seed defined above
    x_true, goal1, goal2, obstacle = pts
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

def random_unique_points_multi(min_dist, max_dist, low, high, num_agents, num_goals, seed=None):
    """
    Returns 2D points (4x2 np.array) that are unique and separated by min distances.

    Args:
        min_dist (float, optional): Minimum distance between each point pair.
        low (float, optional): Lowest x/y value.
        high (float, optional): Highest x/y value.
        num_agents(int): number of agents
        num_goals(int): number of goals

    Returns:
        np.array: 4x2 array, each row corresponds to a point.
    """

    rng = np.random.default_rng(seed)

    while True:
        pts = rng.uniform(low, high, size=(num_agents + num_goals, 2))

        diff = (pts[:, np.newaxis, :] - pts[np.newaxis, :, :])
        diff_squared_sum = (diff**2).sum(axis=2)
        d2 = np.sqrt(diff_squared_sum)

        # --- enforce min_dist for all distinct pairs ---
        np.fill_diagonal(d2, np.inf)          # ignore self distances (0)
        if np.all(d2 >= min_dist):
            return pts
        
def random_goal_assignments_fixed(num_agents, num_goals, goals_per_agent=4):
    """
    num_goals → interpreted as goal indices 0, 1, ..., num_goals-1
    size=goals_per_agent → pick 4 goals
    replace=False → No duplicates within the same agent (guarantees each agent gets distinct goals)"""

    return [
        list(np.random.choice(num_goals, size=goals_per_agent, replace=False))
        for _ in range(num_agents)
    ]

def eval_clf(state, clf_func, dynamics, clf_gain, order=1, second_order_fun = None):
    if order == 1:
        V = clf_func(state)
        grad_V = jax.grad(clf_func)(state)

        L_f_V = jnp.dot(grad_V, dynamics.f(state))
        L_g_V = jnp.dot(grad_V, dynamics.g(state))

        u_coeff_V = L_g_V
        rhs_V = -L_f_V - clf_gain * V

    elif order == 2:
        V, Lg_Lf_V, rhs_V, grad_V = second_order_fun(state, clf_func, dynamics, clf_gain)
        u_coeff_V = Lg_Lf_V

    return V, grad_V, u_coeff_V, rhs_V

def eval_cbf(state, obstacle, cbf_func, dynamics, cbf_gain, order=1, second_order_fun = None):
    
    if order == 1:
        h = cbf_func(state, obstacle)
        grad_h = jax.grad(cbf_func, argnums=0)(state, obstacle)

        L_f_h = jnp.dot(grad_h, dynamics.f(state))
        L_g_h = jnp.dot(grad_h, dynamics.g(state))

        u_coeff_h = L_g_h
        rhs_h = L_f_h + cbf_gain * h

    elif order == 2:
        h, Lg_Lf_h, rhs_h, grad_h = second_order_fun(state, cbf_func, obstacle, cbf_gain, dynamics)
        u_coeff_h = Lg_Lf_h

    return h, grad_h, u_coeff_h, rhs_h.reshape(())

def randomized_multi_agent_sim_params(seed=None):

    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    dt = 0.1
    N = 2000
    clf_slack_penalty = 1.0
    safe_radius = 0.1
    clf_gain = 10.0
    cbf_gain = 1.0

    dynamics = DubinsMultCtrlDynamics() # SimpleDynamics()

    # --- Thresholds ---
    min_dwell_time_threshold = 4.0
    cbf_threshold = 0.00025
    goal_completion_threshold = 0.2 # When using euclidean-based goal completion
    similarity_angle_threshold = 0.1
    u_opt = np.zeros(dynamics.g(np.zeros(dynamics.state_dim)).shape[1])
    time_delay = 0 # number of iterations

    num_agents = 3
    num_goals = 2

    pts = random_unique_points_multi(min_dist=safe_radius, max_dist=0.2, low=-2.0, high=2.0,
                                               num_agents = num_agents, num_goals = num_goals) # This function will automatically use the seed defined above

    agent_pts = pts[:num_agents]
    goal_pts  = pts[num_agents:]

    goal_assignments = random_goal_assignments_fixed(num_agents, num_goals, goals_per_agent = num_goals)

    nominal_controller = None

    # construct automatically
    if isinstance(dynamics, DubinsDynamics):
        min_dwell_time_threshold = 0.8*dt
        cbf_threshold = 0.5 # 0.00025

        v0 = 0.25  # constant velocity

        init_poses = [
            np.array([pt[0], pt[1], v0, np.random.uniform(0, 2*np.pi)])
            for pt in agent_pts
        ]

        clf_func = vanilla_clf_dubins
        cbf_func = partial(vanilla_cbf_circle, safe_radius = safe_radius)

        second_order_fun = partial(vanilla_clf_second_order, k1 = 2.0, k0 = 1.0)

        eval_clf_func = partial(eval_clf, dynamics = dynamics,
                                clf_gain = clf_gain, order = 2,
                                second_order_fun = second_order_fun)

        eval_cbf_func = partial(eval_cbf, dynamics = dynamics, 
                                cbf_gain = cbf_gain, order = 2,
                                second_order_fun = vanilla_cbf_second_order)

        U_MAX = 0.25*jnp.array([1.0])

    if isinstance(dynamics, DubinsMultCtrlDynamics):
        dt = 0.01
        N = 3000
        clf_slack_penalty = 0.1
        safe_radius = 0.1
        clf_gain = 1.0
        cbf_gain = 1e2 # 2.5

        v0 = 0.5  # initial velocity

        init_poses = [
            np.array([pt[0], pt[1], v0, np.random.uniform(0, 2*np.pi)])
            for pt in agent_pts
        ]

        clf_func = vanilla_clf_mult_dubins
        second_order_fun = partial(vanilla_clf_second_order, k1 = 1.0, k0 = 4.0)

        cbf_func = partial(vanilla_cbf_circle, safe_radius = safe_radius)

        eval_clf_func = partial(eval_clf, dynamics = dynamics,
                                clf_gain = clf_gain, order = 2,
                                second_order_fun = second_order_fun)

        eval_cbf_func = partial(eval_cbf, dynamics = dynamics, 
                                cbf_gain = cbf_gain, order = 2,
                                second_order_fun = vanilla_cbf_second_order)

        U_MAX = jnp.array([100.0, 100.0])

        nominal_controller = unicycle_proportional_controller

    elif isinstance(dynamics, SimpleDynamics):
        init_poses = [agent_pts[i] for i in range(len(agent_pts))]
        clf_func = vanilla_clf
        cbf_func = partial(vanilla_cbf_circle, safe_radius = safe_radius)
        eval_clf_func = partial(eval_clf, dynamics = dynamics,
                                clf_gain = clf_gain, order = 1)
        eval_cbf_func = partial(eval_cbf, dynamics = dynamics,
                                cbf_gain = cbf_gain, order = 1)

        U_MAX = 0.25*jnp.array([1.0, 1.0])
    
    m = len(U_MAX)
    var_dim = m + 1
        
    goals = [goal_pts[i] for i in range(len(goal_pts))]

    eval_clf_cpu = jax.jit(eval_clf_func, backend="cpu", static_argnums=(1))  # clf_gain is static
    eval_cbf_cpu = jax.jit(eval_cbf_func, backend="cpu", static_argnums=(2)) # cbf_gain is static

    # --- Pack everything ---
    randomized_params = {
        "dt": dt,
        "N": N,
        "clf_slack_penalty": clf_slack_penalty,
        "safe_radius": safe_radius,
        "clf_gain": clf_gain,
        "cbf_gain": cbf_gain,
        "clf_func": clf_func,
        "cbf_func": cbf_func,
        "eval_cbf_func": eval_cbf_cpu, 
        "eval_clf_func": eval_clf_cpu,
        "U_MAX": U_MAX,
        "var_dim": var_dim,
        "dynamics": dynamics,
        "safe_radius": safe_radius,
        "min_dwell_time_threshold": min_dwell_time_threshold,
        "cbf_threshold": cbf_threshold,
        "goal_completion_threshold": goal_completion_threshold,
        "similarity_angle_threshold": similarity_angle_threshold,
        "u_opt": u_opt,
        "init_poses": init_poses,
        "goals": goals,
        "goal_assignments": goal_assignments,
        "time_delay": time_delay,
        "nominal_controller": nominal_controller,
    }

    return randomized_params

def fixed_multi_sim_params():
    # --- Simulation parameters ---
    dt = 0.01
    N = 1000
    clf_slack_penalty = 1.0
    safe_radius = 0.25
    clf_gain = 10.0
    cbf_gain = 5.0
    U_MAX = 0.5*jnp.array([1.0, 1.0])
    m = len(U_MAX)
    var_dim = m + 1

    dynamics = DubinsDynamics()

    # --- Thresholds ---
    min_dwell_time_threshold = 0.8*dt
    last_switch_time = -min_dwell_time_threshold
    cbf_threshold = 0.5 # 0.00025
    clf_completion_threshold = 0.01 # When using CLF-value based goal completion
    goal_completion_threshold = 0.25 # When using euclidean-based goal completion
    similarity_angle_threshold = 0.1
    time_delay = 50 # number of iterations

    # --- Initial and environment states ---

    goals = [np.array([-1.0, 2.0]),
             np.array([1.0, 0.0]),
             np.array([0.5, -1.0])]

    init_poses = [np.array([-1.0, -0.5]),
                  np.array([-1.5, 1.5]),
                  np.array([0, 1.75])]
    
    goal_assignments = [[0, 1],
                        [1, 2],
                        [0, 2]]

    u_opt = np.zeros(2)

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
        "goal_completion_threshold": goal_completion_threshold,
        "similarity_angle_threshold": similarity_angle_threshold,
        "u_opt": u_opt,
        "init_poses": init_poses,
        "goals": goals,
        "goal_assignments": goal_assignments,
        "time_delay": time_delay 
    }

    return sim_params

def two_agent_dubins_sim_params():
    dt = 0.1
    N = 500
    clf_slack_penalty = 10
    safe_radius = 0.5 # 0.1
    clf_gain = 1.0
    cbf_gain = 10 #2.5
    U_MAX = jnp.array([5.0, 5.0])
    
    dynamics = DubinsMultCtrlDynamics() # DubinsMultCtrlDynamics() # SimpleDynamics()

    m = dynamics.g(np.zeros(dynamics.state_dim)).shape[1]
    var_dim = m + 1

    # --- Thresholds ---
    min_dwell_time_threshold = 4
    last_switch_time = -min_dwell_time_threshold
    cbf_threshold = 5.0
    clf_completion_threshold = 0.05
    similarity_angle_threshold = 0.1
    goal_completion_threshold = 0.1

    # --- Initial and environment states ---
    x_true = np.array([0.0, 0.0, 0.5, np.pi/2])
    goal1 = np.array([0.0, 3.0])
    goal2 = np.array([3.0,  3.0])
    obstacle = np.array([0.5, 0.5, 0.5, 0.75*np.pi])
    u_opt = np.zeros(m)

    nominal_controller = unicycle_proportional_controller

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
        "goal_completion_threshold": goal_completion_threshold,
        "similarity_angle_threshold": similarity_angle_threshold,
        "x_true": x_true,
        "u_opt": u_opt,
        "goal1": goal1,
        "goal2": goal2,
        "obstacle": obstacle,
        "nominal_controller": nominal_controller,
    }

    return sim_params

def patrolling_dubins_sim_params():
    dt = 0.1
    N = 500
    clf_slack_penalty = 10
    safe_radius = 0.5 # 0.1
    clf_gain = 1.0
    cbf_gain = 10 #2.5
    U_MAX = jnp.array([5.0, 5.0])
    
    dynamics = DubinsMultCtrlDynamics() # DubinsMultCtrlDynamics() # SimpleDynamics()

    m = dynamics.g(np.zeros(dynamics.state_dim)).shape[1]
    var_dim = m + 1

    # --- Thresholds ---
    min_dwell_time_threshold = 4
    last_switch_time = -min_dwell_time_threshold
    cbf_threshold = 5.0
    clf_completion_threshold = 0.05
    similarity_angle_threshold = 0.1
    goal_completion_threshold = 0.1

    # --- Initial and environment states ---
    x_true = np.array([0.0, 0.0, 0.5, np.pi/2])
    goal1 = np.array([0.0, 5.0])
    goal2 = np.array([6.0,  5.0])
    obstacle = np.array([3.0, 5.0, 0.5, np.pi])
    u_opt = np.zeros(m)

    nominal_controller = unicycle_proportional_controller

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
        "goal_completion_threshold": goal_completion_threshold,
        "similarity_angle_threshold": similarity_angle_threshold,
        "x_true": x_true,
        "u_opt": u_opt,
        "goal1": goal1,
        "goal2": goal2,
        "obstacle": obstacle,
        "nominal_controller": nominal_controller,
    }

    return sim_params

def fixed_sim_params():
    # --- Simulation parameters ---
    dt = 0.01
    N = 2500
    clf_slack_penalty = 1e3
    safe_radius = 0.6
    clf_gain = 2.5
    cbf_gain = 10.0
    U_MAX = 2*jnp.array([0.1, 0.1])
    m = len(U_MAX)
    var_dim = m + 1

    dynamics = SimpleDynamics()

    # --- Thresholds ---
    min_dwell_time_threshold = 8.0
    last_switch_time = -min_dwell_time_threshold
    cbf_threshold = 0.5 # 0.00025
    clf_completion_threshold = 0.01 # When using CLF-value based goal completion
    goal_completion_threshold = 0.25 # When using euclidean-based goal completion
    similarity_angle_threshold = 0.1

    # --- Initial and environment states ---
    x_true = np.array([0.0, 0.0]) 
    obstacle = np.array([0.0, 1.0])
    goal1 = np.array([0.0, 2.5])
    goal2 = np.array([2.0, 2.5])
    u_opt = np.zeros(2)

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
        "goal_completion_threshold": goal_completion_threshold,
        "similarity_angle_threshold": similarity_angle_threshold,
        "x_true": x_true,
        "u_opt": u_opt,
        "goal1": goal1,
        "goal2": goal2,
        "obstacle": obstacle,
    }

    return sim_params

def fixed_sim_params_dubins():
    dt = 0.1
    N = 2000
    clf_slack_penalty = 10
    safe_radius = 0.5 # 0.1
    clf_gain = 1.0
    cbf_gain = 10 #2.5
    U_MAX = jnp.array([5.0, 5.0])
    
    dynamics = DubinsMultCtrlDynamics() # DubinsMultCtrlDynamics() # SimpleDynamics()

    m = dynamics.g(np.zeros(dynamics.state_dim)).shape[1]
    var_dim = m + 1

    # --- Thresholds ---
    min_dwell_time_threshold = 4
    last_switch_time = -min_dwell_time_threshold
    cbf_threshold = 5.0
    clf_completion_threshold = 0.05
    similarity_angle_threshold = 0.1
    goal_completion_threshold = 0.1

    # --- Initial and environment states ---
    x_true = np.array([-6.0, -6.0, 0.5, np.pi/2])
    goal1 = np.array([-6.0, -1.0])
    goal2 = np.array([-0.15,  -1.0])
    obstacle = np.array([-3.0, -1.0, 0.5, np.pi])
    u_opt = np.zeros(m)

    nominal_controller = unicycle_proportional_controller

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
        "goal_completion_threshold": goal_completion_threshold,
        "similarity_angle_threshold": similarity_angle_threshold,
        "x_true": x_true,
        "u_opt": u_opt,
        "goal1": goal1,
        "goal2": goal2,
        "obstacle": obstacle,
        "nominal_controller": nominal_controller,
    }

    return sim_params

def fixed_sim_LTL_params(seed=None):
    # --- Simulation parameters ---
    dt = 0.01
    N = 10000
    clf_slack_penalty = 1e3
    safe_radius = 0.6
    clf_gain = 2.5
    cbf_gain = 10.0
    U_MAX = 2*jnp.array([0.1, 0.1])
    m = len(U_MAX)
    var_dim = m + 1

    dynamics = SimpleDynamics()

    # --- Thresholds ---
    min_dwell_time_threshold = 8.0
    last_switch_time = -min_dwell_time_threshold
    cbf_threshold = 0.5 # 0.00025
    clf_completion_threshold = 0.3 # When using CLF-value based goal completion
    goal_completion_threshold = 0.1 # When using euclidean-based goal completion
    similarity_angle_threshold = 0.1

    # --- Initial and environment states ---
    x_true = np.array([0.0, 0.0]) 
    obstacle = np.array([0.0, 1.0])
    goal1 = np.array([0.0, 2.5])
    goal2 = np.array([2.0, 2.5])
    u_opt = np.zeros(2)

    # --- LTL Params --- #
    max_xy = 3.0
    min_xy = -3.0

    grid_size = (5, 5)

    num_locs = 3

    # This function will automatically use the seed defined above
    pts = random_unique_points_multi(min_dist=safe_radius, max_dist=0.3,
                                     low=min_xy+goal_completion_threshold,
                                     high=max_xy-goal_completion_threshold,
                                     num_agents = num_locs,
                                     num_goals = num_locs,
                                     seed=seed) 

    pickups = pts[:num_locs]
    dropoffs  = pts[num_locs:]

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
        "goal_completion_threshold": goal_completion_threshold,
        "similarity_angle_threshold": similarity_angle_threshold,
        "x_true": x_true,
        "u_opt": u_opt,
        "goal1": goal1,
        "goal2": goal2,
        "obstacle": obstacle,

        "max_xy": max_xy,
        "min_xy": min_xy,
        "pickups": pickups,
        "dropoffs": dropoffs,
        "grid_size": grid_size,
    }

    return sim_params