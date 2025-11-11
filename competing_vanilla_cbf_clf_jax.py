import jax.numpy as jnp
from jax import jit, grad
from jaxopt import BoxOSQP as OSQP
import numpy as np
from controls import vanilla_cbf_circle as cbf
from controls import vanilla_clf as clf
from dynamics import SimpleDynamics
from sensor import ubiased_noisy_sensor as sensor
from tqdm import tqdm
from deadlock_proximity import prox_func, signed_prox_func
from functools import partial
from plot_utils import ExperimentData, generate_plots

def get_sim_params():
    # --- Simulation parameters ---
    dt = 0.1
    N = 2000
    clf_slack_penalty = 10.0
    safe_radius = 0.1
    clf_gain = 10.0
    cbf_gain = 1.0
    U_MAX = 0.01 * jnp.array([1.0, 1.0])
    m = len(U_MAX)
    var_dim = m + 1

    dynamics = SimpleDynamics()
    solver = OSQP()

    # --- Thresholds ---
    min_dwell_time_threshold = 4.0
    last_switch_time = 0.0
    cbf_threshold = 0.00025
    clf_completion_threshold = 0.1
    similarity_angle_threshold = 0.1

    # --- Initial and environment states ---
    x_true = np.array([-2.0, -1.0])
    u_opt = np.zeros(2)
    goal1 = np.array([0.0, 2.0])
    goal2 = np.array([-2.0, 2.0])
    obstacle = np.array([-2.0, 0.0])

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
        "solver": solver,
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

def sim(sim_params):

    (
        dt, N, clf_slack_penalty, safe_radius,
        clf_gain, cbf_gain, U_MAX, m, var_dim,
        dynamics, solver,
        min_dwell_time_threshold, last_switch_time,
        cbf_threshold, clf_completion_threshold,
        similarity_angle_threshold,
        x_true, u_opt, goal1, goal2, obstacle
    ) = (
        sim_params["dt"], sim_params["N"],
        sim_params["clf_slack_penalty"], sim_params["safe_radius"],
        sim_params["clf_gain"], sim_params["cbf_gain"],
        sim_params["U_MAX"], sim_params["m"], sim_params["var_dim"],
        sim_params["dynamics"], sim_params["solver"],
        sim_params["min_dwell_time_threshold"], sim_params["last_switch_time"],
        sim_params["cbf_threshold"], sim_params["clf_completion_threshold"],
        sim_params["similarity_angle_threshold"],
        sim_params["x_true"], sim_params["u_opt"],
        sim_params["goal1"], sim_params["goal2"], sim_params["obstacle"],
    )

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
    D_list = []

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

    D1 = signed_prox_func(x_true, 
                clf=fixed_goal_clf1,
                grad_h = grad_h_x)
        
    D2 = signed_prox_func(x_true, 
            clf=fixed_goal_clf2,
            grad_h = grad_h_x)

    if V2 < V1:
        current_clf = CLFs[1]
        V = V2
        L_f_V = L_f_V2
        L_g_V = L_g_V2
        grad_V_value = grad_V2
        similarity_angle = D2
    else:
        current_clf = CLFs[0]
        V = V1
        L_f_V = L_f_V1
        L_g_V = L_g_V1
        grad_V_value = grad_V1
        similarity_angle = D1

    reached_goal = [False, False]
    goal_switches = [(current_clf, 0)] # Stores selected goal, and sim iteration where goal was switched. Sim starts with goal 1 at initial location.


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

        # Get reading from sensor
        x_measured = sensor(x_true, t, std=0.001)

        v_x, v_y, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h, grad_V1, grad_V2, grad_h_x = get_function_values_cpu(x_measured, u_opt)

        D1 = signed_prox_func(x_measured, 
                clf=fixed_goal_clf1,
                grad_h = grad_h_x)
        
        D2 = signed_prox_func(x_measured, 
                clf=fixed_goal_clf2,
                grad_h = grad_h_x)

        v_x_list.append(v_x)
        v_y_list.append(v_y)
        D_list.append([D1, D2])
        grad_h_list.append(grad_h_x)

        if V is None and L_f_V is None and L_g_V is None and similarity_angle is None:
            V = V1
            L_f_V = L_f_V1
            L_g_V = L_g_V1
            grad_V_value = grad_V1
            similarity_angle = D1

        time_constraint = t - last_switch_time >= min_dwell_time_threshold
        cbf_constraint = h <= cbf_threshold
        similarity_angle_constraint = similarity_angle >= 1.0 - similarity_angle_threshold 

        g_list.append(dynamics.g(x_measured))
        L_f_h_list.append(L_f_h)
        L_g_h_list.append(L_g_h)

        if not reached_goal[0] and V1 <= clf_completion_threshold:
            reached_goal[0] = True
            logs.append(f"Reached goal 1 at {t}")

        if not reached_goal[1] and V2 <= clf_completion_threshold:
            reached_goal[1] = True
            logs.append(f"Reached goal 2 at {t}")
        
        if time_constraint and (cbf_constraint or similarity_angle_constraint):
            last_switch_time = t

            if current_clf == CLFs[0]:
                current_clf = CLFs[1]
            elif current_clf == CLFs[1]:
                current_clf = CLFs[0]

            goal_switches.append((current_clf, k))
            logs.append(f"Switched to CLF {current_clf} at t = {t:.2f} and x = {x_measured.round(2)}")

        if current_clf != CLFs[1] and reached_goal[0] == True and reached_goal[1] == False:
            current_clf = CLFs[1]

            goal_switches.append((current_clf, k))
            logs.append(f"[Compl] Switched to CLF {current_clf} at t = {t:.2f} and x = {x_measured.round(2)}")

        elif current_clf != CLFs[0] and reached_goal[1] == True and reached_goal [0] == False:
            current_clf = CLFs[0]

            goal_switches.append((current_clf, k))
            logs.append(f"[Compl] Switched to CLF {current_clf} at t = {t:.2f} and x = {x_measured.round(2)}")

        if current_clf == CLFs[0]:
            V = V1
            L_f_V = L_f_V1
            L_g_V = L_g_V1
            grad_V_value = grad_V1
            similarity_angle = D1

        elif current_clf == CLFs[1]:
            V = V2
            L_f_V = L_f_V2
            L_g_V = L_g_V2
            grad_V_value = grad_V2
            similarity_angle = D2
        
        L_f_V_list.append(L_f_V)
        L_g_V_list.append(L_g_V)
        grad_V_list.append(grad_V_value)
        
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
            logs.append(f"Completion time: {t}")
            break

    exp_data = ExperimentData(
        x_traj=np.array(x_traj),
        goal1=goal1,
        goal2=goal2,
        goal_switches=goal_switches,
        obstacle=obstacle,
        safe_radius=safe_radius,
        end_iter=end_iter,
        dt=dt,
        L_f_V_list=L_f_V_list,
        L_g_V_list=L_g_V_list,
        L_f_h_list=L_f_h_list,
        L_g_h_list=L_g_h_list,
        v_x_list=v_x_list,
        v_y_list=v_y_list,
        data=data,
        u_opt_list=u_opt_list,
        grad_h_list=grad_h_list,
        grad_V_list=grad_V_list,
        g_list=g_list,
        D_list=D_list,
    )

    return exp_data, logs

def main():
    sim_params = get_sim_params()
    exp_data, logs = sim(sim_params)
    generate_plots(exp_data, logs, save=True)

if __name__ == "__main__":
    main()