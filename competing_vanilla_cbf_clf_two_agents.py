import os
import numpy as np
from tqdm import tqdm
from functools import partial

import jax.numpy as jnp
from jax.scipy.stats import norm
from jax import jit, grad
from jaxopt import BoxOSQP as OSQP

from sim_setup import *
from deadlock_proximity import signed_prox_func

from plot_utils import ExperimentData, generate_plots, competing_agents
import matplotlib.pyplot as plt

from controls import vanilla_cbf_circle as cbf
from controls import vanilla_clf as clf
from sensor import ubiased_noisy_sensor as sensor

np.set_printoptions(precision=3, suppress=True) # for printing np arrays with precision 3

def sim(sim_params, case):

    (
        dt, N, clf_slack_penalty, safe_radius,
        clf_gain, cbf_gain, U_MAX, m, var_dim,
        dynamics,
        min_dwell_time_threshold, last_switch_time,
        cbf_threshold, clf_completion_threshold,
        similarity_angle_threshold,
        x_true, u_opt, goal1, goal2, agent2_pos
    ) = (
        sim_params["dt"], sim_params["N"],
        sim_params["clf_slack_penalty"], sim_params["safe_radius"],
        sim_params["clf_gain"], sim_params["cbf_gain"],
        sim_params["U_MAX"], sim_params["m"], sim_params["var_dim"],
        sim_params["dynamics"],
        sim_params["min_dwell_time_threshold"], sim_params["last_switch_time"],
        sim_params["cbf_threshold"], sim_params["clf_completion_threshold"],
        sim_params["similarity_angle_threshold"],
        sim_params["x_true"], sim_params["u_opt"],
        sim_params["goal1"], sim_params["goal2"], sim_params["obstacle"],
    )

    agent2_U_MAX = 0.5*U_MAX

    gauss_scale_factor = 20

    solver = OSQP()

    logs = []

    x_traj = []  # agent trajectory
    u_traj = []  # agent control inputs
    agent2_traj = [] # osbtacle trajectory

    grad_V_list = []
    grad_h_list = []

    D_list = []

    data = {}
    data["V1"] = []
    data["V2"] = []
    data["CBF"] = []

    x_traj.append(x_true)
    agent2_traj.append(agent2_pos)

    grad_V = grad(clf, argnums=0) # ∇V(x)
    grad_h = grad(cbf, argnums=0) # ∇h(x) 

    fixed_goal_clf1 = partial(clf, goal=goal1)
    fixed_goal_clf2 = partial(clf, goal=goal2)

    def get_function_values(x, obs_pos, u_opt, goal_1, goal_2):

        # Record speed
        x_dot = (dynamics.f(x) + dynamics.g(x) @ u_opt)
        v_x = x_dot[0]
        v_y = x_dot[1]

        # Compute CLF components based on belief (x)
        V1 = clf(x, goal_1)
        grad_V1_x = grad_V(x, goal_1)
        L_f_V1 = jnp.dot(grad_V1_x.T, dynamics.f(x))
        L_g_V1 = jnp.dot(grad_V1_x.T, dynamics.g(x))

        V2 = clf(x, goal_2)
        grad_V2_x = grad_V(x, goal_2)
        L_f_V2 = jnp.dot(grad_V2_x.T, dynamics.f(x))
        L_g_V2 = jnp.dot(grad_V2_x.T, dynamics.g(x))

        # Compute CBF components based on belief (x)
        h = cbf(x, obs_pos, safe_radius)
        grad_h_x = grad_h(x, obs_pos, safe_radius)
        L_f_h = jnp.dot(grad_h_x.T, dynamics.f(x))
        L_g_h = jnp.dot(grad_h_x.T, dynamics.g(x))

        return v_x, v_y, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h, grad_V1_x, grad_V2_x, grad_h_x
    
    get_function_values_cpu = jit(get_function_values, backend='cpu')

    # -------------------------------------------------- Initial agent setup -----------------------------------------------------------

    # In the beginning, select the CLF that's easier to reach
    V = None
    L_f_V = None
    L_g_V = None
    grad_V_value = None
    similarity_angle = None

    CLFs = [1, 2]
    _, _, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h, grad_V1, grad_V2, grad_h_x = get_function_values_cpu(x_true,
                                                                                                                    agent2_pos, u_opt,
                                                                                                                    goal1,
                                                                                                                    goal2)

    clf_values = np.array([V1, V2])
    reached_goal = [False, False]

    D1 = gauss_scale_factor*norm.pdf(h, loc=0.0, scale=gauss_scale_factor*0.4)*signed_prox_func(x_true, 
                clf=fixed_goal_clf1,
                grad_h = grad_h_x)
        
    D2 = gauss_scale_factor*norm.pdf(h, loc=0.0, scale=gauss_scale_factor*0.4)*signed_prox_func(x_true, 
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
    
    # -------------------------------------------------- Initial agent2 setup -----------------------------------------------------------

    # Use the same function to get CLF values for agent2tacle
    _, _, agent2_V1, agent2_L_f_V1, agent2_L_g_V1, agent2_V2, agent2_L_f_V2, agent2_L_g_V2, _, _, _, _, _, _ = get_function_values_cpu(agent2_pos,
                                                                                                                 x_true,
                                                                                                                 u_opt,
                                                                                                                 goal1,
                                                                                                                 goal2)

    agent2_reached_goal = [False, False]

    current_agent2_clf = None
    agent2_V = None
    agent2_L_f_V = None
    agent2_L_g_V = None

    # if current_clf == CLFs[1]:
    #     current_agent2_clf = CLFs[1]
    #     agent2_V = agent2_V2
    #     agent2_L_f_V = agent2_L_f_V2
    #     agent2_L_g_V = agent2_L_g_V2
    # else:
    current_agent2_clf = CLFs[0]
    agent2_V = agent2_V1
    agent2_L_f_V = agent2_L_f_V1
    agent2_L_g_V = agent2_L_g_V1

    # -------------------------------------------------- QP Function -----------------------------------------------------------

    def solve_qp(V, L_f_V, L_g_V, h, L_f_h, L_g_h, u_max):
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
            u_max, 
            jnp.inf # no upper limit on slack
        ])

        l = jnp.hstack([
            -jnp.inf, # No lower limit on CLF condition
            -jnp.inf, # No lower limit on CBF condition
            -u_max,
            0.0 # slack can't be negative
        ])

        sol = solver.run(params_obj=(Q, c), params_eq=A, params_ineq=(l, u)).params
        return sol

    solve_qp_cpu = jit(solve_qp, backend='cpu')
    # -------------------------------------------------- Sim Loop -----------------------------------------------------------

    end_iter = N - 1 # In case the simulation DOESN'T exit early, end_iter will just fall back on the default value: the max number of iterations.

    # Simulation loop
    for k in tqdm(range(N), desc="Simulating"):
        t = k * dt

        # ----------- Update agent2 -----------

        if agent2_V is None and agent2_L_f_V is None and agent2_L_g_V is None:
            agent2_V = agent2_V1
            agent2_L_f_V = agent2_L_f_V1
            agent2_L_g_V = agent2_L_g_V1

        _, _, agent2_V1, agent2_L_f_V1, agent2_L_g_V1, agent2_V2, agent2_L_f_V2, agent2_L_g_V2, _, _, _, agent2_grad_V1, agent2_grad_V2, _ = get_function_values_cpu(agent2_pos, 
                                                                                                                                            x_true,
                                                                                                                                            u_opt,
                                                                                                                                            goal1,
                                                                                                                                            goal2)

        if not agent2_reached_goal[0] and agent2_V1 <= clf_completion_threshold:
            agent2_reached_goal[0] = True
            agent2_reached_goal[1] = False

        if not agent2_reached_goal[1] and agent2_V2 <= clf_completion_threshold:
            agent2_reached_goal[1] = True
            agent2_reached_goal[0] = False

        if current_agent2_clf != CLFs[1] and agent2_reached_goal[0] == True and agent2_reached_goal[1] == False:
            current_agent2_clf = CLFs[1]

        elif current_agent2_clf != CLFs[0] and agent2_reached_goal[1] == True and agent2_reached_goal [0] == False:
            current_agent2_clf = CLFs[0]

        if current_agent2_clf == CLFs[0]:
            agent2_V = agent2_V1
            agent2_L_f_V = agent2_L_f_V1
            agent2_L_g_V = agent2_L_g_V1

        elif current_agent2_clf == CLFs[1]:
            agent2_V = agent2_V2
            agent2_L_f_V = agent2_L_f_V2
            agent2_L_g_V = agent2_L_g_V2

        agent2_sol = solve_qp_cpu(agent2_V, agent2_L_f_V, agent2_L_g_V, 0, 0, jnp.zeros((2, )), agent2_U_MAX) # no agent2tacle information requried 

        agent2_u_sol = jnp.array([agent2_sol.primal[0][:2]]).reshape(-1, 1)
        agent2_u_opt = jnp.clip(agent2_u_sol, -agent2_U_MAX.reshape(-1,1), agent2_U_MAX.reshape(-1,1)).flatten()
        
        agent2_pos = agent2_pos + (dynamics.f(agent2_pos) + dynamics.g(agent2_pos) @ agent2_u_opt)

        agent2_traj.append(agent2_pos)

        # ----------- Update Agent ------------

        # Get reading from sensor
        x_measured = sensor(x_true, t, std=0.001)

        _, _, V1, L_f_V1, L_g_V1, V2, L_f_V2, L_g_V2, h, L_f_h, L_g_h, grad_V1, grad_V2, grad_h_x = get_function_values_cpu(x_measured, agent2_pos, u_opt,
                                                                                                                            goal1,
                                                                                                                            goal2)


        clf_values[0] = V1
        clf_values[1] = V2

        D1 = gauss_scale_factor*norm.pdf(h, loc=0.0, scale=gauss_scale_factor*0.4)*signed_prox_func(x_measured, 
                clf=fixed_goal_clf1,
                grad_h = grad_h_x)
        
        D2 = gauss_scale_factor*norm.pdf(h, loc=0.0, scale=gauss_scale_factor*0.4)*signed_prox_func(x_measured, 
                clf=fixed_goal_clf2,
                grad_h = grad_h_x)

        D_list.append([D1, D2])

        if V is None and L_f_V is None and L_g_V is None and similarity_angle is None:
            V = V1
            L_f_V = L_f_V1
            L_g_V = L_g_V1
            similarity_angle = D1

        if not reached_goal[0] and V1 <= clf_completion_threshold:
            reached_goal[0] = True
            logs.append(f"Reached goal 1 at {t:.3f} and x = {np.round(x_measured, 3)}")

        if not reached_goal[1] and V2 <= clf_completion_threshold:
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
            L_f_V = L_f_V1
            L_g_V = L_g_V1
            similarity_angle = D1
            grad_V_value = grad_V1

        elif current_clf == CLFs[1]:
            V = V2
            L_f_V = L_f_V2
            L_g_V = L_g_V2
            similarity_angle = D2
            grad_V_value = grad_V2

        grad_V_list.append(grad_V_value)
        grad_h_list.append(grad_h_x)
        
        sol = solve_qp_cpu(V, L_f_V, L_g_V,
                        h, L_f_h, L_g_h, U_MAX)

        u_sol = jnp.array([sol.primal[0][:2]]).reshape(-1, 1)
        u_opt = jnp.clip(u_sol, -U_MAX.reshape(-1,1), U_MAX.reshape(-1,1)).flatten()
        
        x_true = x_true + (dynamics.f(x_true) + dynamics.g(x_true) @ u_opt)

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

    fig, ax, anim = competing_agents(x_traj, agent2_traj, goal1, goal2, goal_switches_list, safe_radius)

    plt.show()

    def anim_save_progress(desc="Saving animation"):
        pbar = {"obj": None}  # mutable holder

        def progress(i, n):
            if pbar["obj"] is None:
                pbar["obj"] = tqdm(total=n, desc=desc, unit="frame")
            pbar["obj"].update(1)
            if i + 1 == n:
                pbar["obj"].close()

        return progress

    anim.save(
        f"competing_agents_traj_{case}.gif",
        dpi=150,
        writer="pillow",
        progress_callback=anim_save_progress(),
    )

    exp_data = ExperimentData(
        x_traj=np.array(x_traj),
        goal1=goal1,
        goal2=goal2,
        goal_switches=goal_switches_list,
        obstacle=agent2_traj[0],
        safe_radius=safe_radius,
        end_iter=end_iter,
        dt=dt,
        data=data,
        D_list=D_list,
        grad_h_list = grad_h_list,
        grad_V_list = grad_V_list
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

def main(case):
    sim_params = fixed_sim_params()
    exp_data, logs = sim(sim_params, case)
    # sim(sim_params, case)
    generate_plots(exp_data, logs, sim_params, save=False)

if __name__ == "__main__":

    RUN_BATCH = False # set False to run single experiment

    if RUN_BATCH:
        for case in ["no_switch", "barrier", "cos_sim", "mixed"]:
            print(f"------- Case ------- {case}")
            batch(N=500, case=case) # no_switch, barrier, cos_sim, mixed
    else:
        main(case = "cos_sim")