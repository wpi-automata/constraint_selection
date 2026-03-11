import os
import numpy as np
from tqdm import tqdm
from functools import partial

import jax.numpy as jnp
from jax import jit
from jaxopt import BoxOSQP as OSQP

# from Core.controls import vanilla_cbf_circle_higher_order as cbf, dubins_goal_clf_analytical_terms as second_order_clf, vanilla_clf_dubins_2D as clf

from Core.controls import vanilla_cbf_circle, vanilla_cbf_second_order as second_order_cbf, vanilla_clf_second_order as second_order_clf, vanilla_clf_dubins as clf_func

from Sim.sim_setup import *
from Sim.deadlock_proximity import signed_prox_func

from Plotting.plot_utils import ExperimentData, generate_plots, sim_info

np.set_printoptions(precision=3, suppress=True) # for printing np arrays with precision 3

def sim(sim_params, case):

    (
        dt, N, clf_slack_penalty, safe_radius,
        clf_gain, cbf_gain, U_MAX, var_dim,
        dynamics,
        min_dwell_time_threshold, last_switch_time,
        cbf_threshold,
        goal_completion_threshold,
        similarity_angle_threshold,
        x_true, u_opt, goal1, goal2, obstacle,
        nominal_controller
    ) = (
        sim_params["dt"], sim_params["N"],
        sim_params["clf_slack_penalty"], sim_params["safe_radius"],
        sim_params["clf_gain"], sim_params["cbf_gain"],
        sim_params["U_MAX"], sim_params["var_dim"],
        sim_params["dynamics"],
        sim_params["min_dwell_time_threshold"], sim_params["last_switch_time"],
        sim_params["cbf_threshold"], 
        sim_params["goal_completion_threshold"],
        sim_params["similarity_angle_threshold"],
        sim_params["x_true"], sim_params["u_opt"],
        sim_params["goal1"], sim_params["goal2"], sim_params["obstacle"],
        sim_params["nominal_controller"]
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
    D_list = []

    data = {}
    data["V1"] = []
    data["V2"] = []
    data["CBF"] = []

    x_traj.append(x_true)

    goals = [goal1, goal2]

    fixed_goal_clf1 = partial(clf_func, goal=goal1)
    fixed_goal_clf2 = partial(clf_func, goal=goal2)
    cbf = partial(vanilla_cbf_circle, safe_radius=safe_radius)

    def get_function_values(x, u_opt, clf_1, clf_2):

        # Record speed
        x_dot = (dynamics.f(x) + dynamics.g(x) @ u_opt)
        v_x = x_dot[0]
        v_y = x_dot[1]

        V1, Lg_Lf_V1, rhs_V1, grad_V1_x = second_order_clf(x, clf_1, dynamics, clf_gain, k1=1.0, k0=4.0)

        V2, Lg_Lf_V2, rhs_V2, grad_V2_x = second_order_clf(x, clf_2, dynamics, clf_gain, k1=1.0, k0=4.0)

        h, Lg_Lf_h, rhs, grad_h_x = second_order_cbf(x, cbf, obstacle, cbf_gain, dynamics)

        return v_x, v_y, V1, Lg_Lf_V1, rhs_V1, V2, Lg_Lf_V2, rhs_V2, grad_V1_x, grad_V2_x, grad_h_x, h, Lg_Lf_h, rhs

    # In the beginning, select the CLF that's easier to reach
    V = None
    Lg_Lf_V = None
    rhs_V = None
    grad_V_value = None
    similarity_angle = None

    CLFs = [1, 2]
    v_x, v_y, V1, Lg_Lf_V1, rhs_V1, V2, Lg_Lf_V2, rhs_V2, grad_V1_x, grad_V2_x, grad_h_x, h, Lg_Lf_h, rhs = get_function_values(x_true, u_opt, fixed_goal_clf1, fixed_goal_clf2)

    clf_values = np.array([V1, V2])
    reached_goal = [False, False]

    D1 = signed_prox_func(x_true, 
                clf=fixed_goal_clf1,
                grad_h = grad_h_x)
        
    D2 = signed_prox_func(x_true, 
            clf=fixed_goal_clf2,
            grad_h = grad_h_x)

    if V2 < V1:
        current_clf = CLFs[1]
        V = V2
        Lg_Lf_V = Lg_Lf_V2
        rhs_V = rhs_V2
        grad_V_value = grad_V2_x
        similarity_angle = D2
    else:
        current_clf = CLFs[0]
        V = V1
        Lg_Lf_V = Lg_Lf_V1
        rhs_V = rhs_V1
        grad_V_value = grad_V1_x
        similarity_angle = D1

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

    def solve_qp(state, goal, Lg_Lf_V, rhs_V, Lg_Lf_h, rhs):
        # QP Matrices
        Q = jnp.eye(var_dim)
        Q = Q.at[-1, -1].set(2*clf_slack_penalty)
        # u_nom = jnp.array([0.0])

        if nominal_controller is not None:
            u_nom = nominal_controller(state, goal)
            c = jnp.append(-2.0*u_nom.flatten(), 0.0) # for no u_nom, set linear cost c = jnp.zeros(3) 
        else:
            c = jnp.zeros(var_dim)
       
        A_rows = []
        u_rows = []
        l_rows = []

        # CLF
        if nominal_controller is None:
            A_rows.append(jnp.concatenate((Lg_Lf_V, jnp.array([-1.0])))[None, :])
            u_rows.append((rhs_V + 1e-6).squeeze())
            l_rows.append(-jnp.inf)

        # CBF
        A_rows.append(jnp.concatenate((-Lg_Lf_h, jnp.array([0.0])))[None, :])
        u_rows.append((rhs).squeeze())
        l_rows.append(-jnp.inf)

        # Control values and slack
        A_rows.append(jnp.eye(var_dim))
        u_rows.append(jnp.hstack([U_MAX, jnp.inf]))
        l_rows.append(jnp.hstack([-U_MAX, 0.0]))

        A = jnp.vstack(A_rows)
        u = jnp.hstack(u_rows)
        l = jnp.hstack(l_rows)

        # A = jnp.vstack([
        #     # jnp.concatenate((Lg_Lf_V, jnp.array([-1.0])))[None, :],  # LgLfV u <= -[omega_1 omega_2].T @[V_dot V] - Lf^2V
        #     jnp.concatenate((-Lg_Lf_h, jnp.array([0.0])))[None, :], # LHS of: -LgLfh u <= -[alpha1 alpha2].T @ [Lfh h] + Lf^2h
        #     jnp.eye(var_dim)
        # ])
    
        # u = jnp.hstack([
        #     # (rhs_V + 1e-6).squeeze(),
        #     (rhs).squeeze(), # RHS of: -LgLfh u <= -[alpha1 alpha2].T @ [Lfh h] + Lf^2h
        #     U_MAX, 
        #     jnp.inf # no upper limit on slack
        # ])

        # l = jnp.hstack([
        #     # -jnp.inf, # No lower limit on CLF condition
        #     -jnp.inf, # No lower limit on CBF condition
        #     -U_MAX,
        #     0.0 # slack can't be negative
        # ])

        sol = solver.run(params_obj=(Q, c), params_eq=A, params_ineq=(l, u)).params
        return sol


    get_function_values_cpu = jit(get_function_values, backend='cpu', static_argnums=(2, 3))
    solve_qp_cpu = jit(solve_qp, backend='cpu')

    end_iter = N - 1 # In case the simulation DOESN'T exit early, end_iter will just fall back on the default value: the max number of iterations.

    # Simulation loop
    for k in tqdm(range(N), desc="Simulating"):
        t = k * dt

        # Get reading from sensor
        x_measured = x_true # sensor(x_true, t, std=0.001)

        v_x, v_y, V1, Lg_Lf_V1, rhs_V1, V2, Lg_Lf_V2, rhs_V2, grad_V1_x, grad_V2_x, grad_h_x, h, Lg_Lf_h, rhs = get_function_values_cpu(x_measured, u_opt, fixed_goal_clf1, fixed_goal_clf2)

        clf_values[0] = V1
        clf_values[1] = V2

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

        if V is None and Lg_Lf_V is None and rhs_V is None and similarity_angle is None:
            V = V1
            Lg_Lf_V = Lg_Lf_V1
            rhs_V = rhs_V1
            grad_V_value = grad_V1_x
            similarity_angle = D1

        g_list.append(dynamics.g(x_measured))
        # L_f_h_list.append(L_f_h)
        # L_g_h_list.append(L_g_h)

        if not reached_goal[0] and jnp.linalg.norm(x_true[:2] - goal1) <= goal_completion_threshold:
            reached_goal[0] = True
            logs.append(f"Reached goal 1 at {t:.3f} and x = {np.round(x_measured, 3)}")

        if not reached_goal[1] and jnp.linalg.norm(x_true[:2] - goal2) <= goal_completion_threshold:
            reached_goal[1] = True
            logs.append(f"Reached goal 2 at {t:.3f} and x = {np.round(x_measured, 3)}")

        if not case == "no_switch":

            time_constraint = t - last_switch_time >= min_dwell_time_threshold

            cbf_constraint = h <= cbf_threshold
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
                    logs.append(f"[CBF/Sim_Ang] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_measured, 3)}")
                else:
                    smallest_clf = np.argmin(clf_values)
                    if smallest_clf != clf_values[current_clf - 1] and not reached_goal[smallest_clf]:
                            current_clf = int(smallest_clf) + 1
                            goal_switches[k] = current_clf
                            logs.append(f"[Smallest_CLF] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_measured, 3)}")

        if current_clf != CLFs[1] and reached_goal[0] == True and reached_goal[1] == False:
            current_clf = CLFs[1]

            goal_switches[k] = current_clf
            logs.append(f"[Compl] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_measured, 3)}")

        elif current_clf != CLFs[0] and reached_goal[1] == True and reached_goal [0] == False:
            current_clf = CLFs[0]

            goal_switches[k] = current_clf
            logs.append(f"[Compl] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_measured, 3)}")

        if current_clf == CLFs[0]:
            V = V1
            Lg_Lf_V = Lg_Lf_V1
            rhs_V = rhs_V1
            grad_V_value = grad_V1_x
            similarity_angle = D1
        elif current_clf == CLFs[1]:
            V = V2
            Lg_Lf_V = Lg_Lf_V2
            rhs_V = rhs_V2
            grad_V_value = grad_V2_x
            similarity_angle = D2
        
        # L_f_V_list.append(L_f_V)
        # L_g_V_list.append(L_g_V)
        grad_V_list.append(grad_V_value)
        
        # Lg_Lf_V_list.append(Lg_Lf_V)
        # rhs_V_list.append(rhs_V)

        sol =  solve_qp_cpu(x_true, goals[current_clf-1], Lg_Lf_V, rhs_V, Lg_Lf_h, rhs)
        u_sol = jnp.array(sol.primal[0][:-1]).reshape(-1, 1)
        u_opt = jnp.clip(u_sol, -U_MAX.reshape(-1,1), U_MAX.reshape(-1,1)).flatten()

        u_opt_list.append(u_opt)
        
        x_true = x_true + dt * dynamics.x_dot(x_true, u_opt)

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

    # plt.figure()
    # plt.plot(np.array(Lg_Lf_V_list), label="Lg_Lf_V")
    # plt.plot(np.array(rhs_V_list), label="rhs_V")
    # plt.xlabel("timestamp")
    # plt.ylabel("value")
    # plt.grid(True)

    exp_data = ExperimentData(
        state_traj=np.array(x_traj),
        goal1=goal1,
        goal2=goal2,
        goal_switches=goal_switches_list,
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
        D_list=D_list
    )

    return exp_data, logs

def batch(N=3, case="cos_sim"):
    base_dir = os.path.join(os.getcwd(), "Results")
    os.makedirs(base_dir, exist_ok=True)

    # tqdm progress bar over all experiments
    for i in tqdm(range(N), desc="Randomized experiments", unit="exp"):
        # --- Randomize parameters ---
        sim_params = randomized_sim_params(i)

        # --- Run simulation ---
        exp_data, logs = sim(sim_params, case)

        # --- Prepare output folder ---
        exp_dir = os.path.join(base_dir, "batch", case, str(i))
        os.makedirs(exp_dir, exist_ok=True)

        # --- Generate and save plots ---
        generate_plots(exp_data, logs, sim_params, save=True, output_dir=exp_dir)

        tqdm.write(f"Saved results for experiment {i} → {exp_dir}")

    print(f"\nAll {N} experiments completed. Results saved in {base_dir}")

def main(case, exp_dir = "Results"):
    sim_params = fixed_sim_params()
    exp_data, logs = sim(sim_params, case)
    sim_info(sim_params, logs, save=False, output_dir=exp_dir)
    generate_plots(exp_data, save=False, output_dir=exp_dir, plot=["traj", "controls", 'velocities'])

if __name__ == "__main__":

    RUN_BATCH = False   # set False to run single experiment

    if RUN_BATCH:
        for case in ["no_switch", "barrier", "cos_sim", "mixed"]:
            print(f"------- Case ------- {case}")
            batch(N=1, case=case) # no_switch, barrier, cos_sim, mixed
    else:
        main(case = "cos_sim")