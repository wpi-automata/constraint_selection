import numpy as np
from tqdm import tqdm
from functools import partial
import os

from jax import jit, grad;
from jax.scipy.stats import norm
from jaxopt import BoxOSQP as OSQP

from Core.controls import vanilla_cbf_circle, vanilla_cbf_second_order as second_order_cbf, vanilla_clf_second_order as second_order_clf, vanilla_clf_dubins as clf
from Core.sensor import ubiased_noisy_sensor as sensor

from Sim.sim_setup import *
from Sim.deadlock_proximity import signed_prox_func

from Plotting.plot_utils import ExperimentData, generate_plots, animate_patrol, animate, sim_info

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
        x_true, u_opt, goal1, goal2, obs_pos,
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

    OBS_U_MAX = jnp.array([[0.5, 0.0],[0.0, 5.0]])@U_MAX

    gauss_scale_factor = 20

    solver = OSQP()

    logs = []

    x_traj = []  # agent trajectory
    u_traj = []  # agent control inputs
    obs_traj = [] # osbtacle trajectory

    grad_V_list = []
    grad_h_list = []

    D_list = []

    data = {}
    data["V1"] = []
    data["V2"] = []
    data["CBF"] = []

    x_traj.append(x_true)
    obs_traj.append(obs_pos)

    cbf = partial(vanilla_cbf_circle, safe_radius=safe_radius)

    grad_V = grad(clf, argnums=0) # ∇V(x)
    grad_h = grad(cbf, argnums=0) # ∇h(x) 

    fixed_goal_clf1 = partial(clf, goal=goal1)
    fixed_goal_clf2 = partial(clf, goal=goal2)

    obs_goal1 = goal1 # goal1-np.array([0.0, 1.0])
    obs_goal2 = goal2 # goal2-np.array([0.0, 1.0])
    fixed_goal_obs_clf1 = partial(clf, goal=obs_goal1)
    fixed_goal_obs_clf2 = partial(clf, goal=obs_goal2)

    def get_function_values(x, obstacle, clf_1, clf_2):

        V1, Lg_Lf_V1, rhs_V1, grad_V1_x = second_order_clf(x, clf_1, dynamics, clf_gain, k1=1.0, k0=4.0)

        V2, Lg_Lf_V2, rhs_V2, grad_V2_x = second_order_clf(x, clf_2, dynamics, clf_gain, k1=1.0, k0=4.0)

        h, Lg_Lf_h, rhs_h, grad_h_x = second_order_cbf(x, cbf, obstacle, cbf_gain, dynamics)

        return V1, Lg_Lf_V1, rhs_V1, V2, Lg_Lf_V2, rhs_V2, grad_V1_x, grad_V2_x, grad_h_x, h, Lg_Lf_h, rhs_h

    # get_function_values_cpu = jit(get_function_values, backend='cpu')

    # -------------------------------------------------- Initial agent setup -----------------------------------------------------------

    # In the beginning, select the CLF that's easier to reach
    V = None
    L_f_V = None
    L_g_V = None
    grad_V_value = None
    similarity_angle = None
    current_goal = None

    CLFs = [1, 2]
    V1, Lg_Lf_V1, rhs_V1, V2, Lg_Lf_V2, rhs_V2, grad_V1, grad_V2, grad_h_x, h, Lg_Lf_h, rhs_h = get_function_values(x_true, obs_pos, fixed_goal_clf1, fixed_goal_clf2)
    clf_values = np.array([V1, V2])
    reached_goal = [False, False]

    D1 = gauss_scale_factor*norm.pdf(h, loc=0.0, scale=gauss_scale_factor*0.4)*signed_prox_func(x_true, clf=fixed_goal_clf1, grad_h = grad_h_x)
    D2 = gauss_scale_factor*norm.pdf(h, loc=0.0, scale=gauss_scale_factor*0.4)*signed_prox_func(x_true, clf=fixed_goal_clf2, grad_h = grad_h_x)

    if V2 < V1:
        current_clf = CLFs[1]
        V = V2
        L_f_V = np.nan # L_f_V2
        L_g_V = np.nan #L_g_V2
        grad_V_value = grad_V2
        similarity_angle = D2

        Lg_Lf_V = Lg_Lf_V2
        rhs_V = rhs_V2
        current_goal = goal2
    else:
        current_clf = CLFs[0]
        V = V1
        L_f_V = np.nan # L_f_V1
        L_g_V = np.nan # L_g_V1
        grad_V_value = grad_V1
        similarity_angle = D1

        Lg_Lf_V = Lg_Lf_V1
        rhs_V = rhs_V1
        current_goal = goal1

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
    
    # -------------------------------------------------- Initial obs setup -----------------------------------------------------------

    # Use the same function to get CLF values for obstacle
    obs_V1, obs_Lg_Lf_V1, obs_rhs_V1, obs_V2, obs_Lg_Lf_V2, obs_rhs_V2, _, _, _, _, _, _ = get_function_values(obs_pos, np.zeros(obs_pos.shape), fixed_goal_obs_clf1, fixed_goal_obs_clf2)

    obs_reached_goal = [False, False]

    current_obs_clf = None
    obs_V = None
    obs_L_f_V = None
    obs_L_g_V = None

    if current_clf == CLFs[1]:
        current_obs_clf = CLFs[1]
        obs_V = obs_V2
        obs_L_f_V = np.nan # obs_L_f_V2
        obs_L_g_V = np.nan # obs_L_g_V2

        obs_goal = obs_goal2
        obs_Lg_Lf_V = obs_Lg_Lf_V2
        obs_rhs_V = obs_rhs_V2
    else:
        current_obs_clf = CLFs[0]
        obs_V = obs_V1
        obs_L_f_V = np.nan # obs_L_f_V1
        obs_L_g_V = np.nan # obs_L_g_V1

        obs_goal = obs_goal1
        obs_Lg_Lf_V = obs_Lg_Lf_V1
        obs_rhs_V = obs_rhs_V1

    # -------------------------------------------------- QP Function -----------------------------------------------------------

    def solve_qp(state, goal, Lg_Lf_V, rhs_V, Lg_Lf_h, rhs_h):
        # QP Matrices
        Q = jnp.eye(var_dim)
        Q = Q.at[-1, -1].set(2*clf_slack_penalty)

        c = jnp.zeros(var_dim) # for no u_nom, set linear cost to zero
       
        A_rows = []
        u_rows = []
        l_rows = []

        # CLF
        if nominal_controller is None:
            A_rows.append(jnp.concatenate((Lg_Lf_V, jnp.array([-1.0])))[None, :])
            u_rows.append((rhs_V + 1e-6).squeeze())
            l_rows.append(-jnp.inf)
        else:
            u_nom = nominal_controller(state, goal)
            c = jnp.append(-2.0*u_nom.flatten(), 0.0)

        # CBF
        A_rows.append(jnp.concatenate((-Lg_Lf_h, jnp.array([0.0])))[None, :])
        u_rows.append((rhs_h).squeeze())
        l_rows.append(-jnp.inf)

        # Control values and slack
        A_rows.append(jnp.eye(var_dim))
        u_rows.append(jnp.hstack([U_MAX, jnp.inf]))
        l_rows.append(jnp.hstack([-U_MAX, 0.0]))

        A = jnp.vstack(A_rows)
        u = jnp.hstack(u_rows)
        l = jnp.hstack(l_rows)

        sol = solver.run(params_obj=(Q, c), params_eq=A, params_ineq=(l, u)).params
        return sol

    solve_qp_cpu = jit(solve_qp, backend='cpu')
    
    # -------------------------------------------------- Sim Loop -----------------------------------------------------------

    end_iter = N - 1 # In case the simulation DOESN'T exit early, end_iter will just fall back on the default value: the max number of iterations.

    # Simulation loop
    for k in tqdm(range(N), desc="Simulating"):
        t = k * dt

        # ----------- Update Obstacle -----------

        if obs_V is None and obs_L_f_V is None and obs_L_g_V is None:
            obs_V = obs_V1
            obs_L_f_V = np.nan #  obs_L_f_V1
            obs_L_g_V = np.nan #  obs_L_g_V1

            obs_goal = obs_goal1
            obs_Lg_Lf_V1 = obs_Lg_Lf_V1
            obs_rhs_V = obs_rhs_V1

        obs_V1, obs_Lg_Lf_V1, obs_rhs_V1, obs_V2, obs_Lg_Lf_V2, obs_rhs_V2, _, _, _, _, _, _ = get_function_values(obs_pos, np.zeros(obs_pos.shape), fixed_goal_obs_clf1, fixed_goal_obs_clf2)

        if not obs_reached_goal[0] and np.linalg.norm(obs_pos[:2] - obs_goal1) <= goal_completion_threshold/10:
            obs_reached_goal[0] = True
            obs_reached_goal[1] = False

        if not obs_reached_goal[1] and np.linalg.norm(obs_pos[:2] - obs_goal2) <= goal_completion_threshold/10:
            obs_reached_goal[1] = True
            obs_reached_goal[0] = False

        if current_obs_clf != CLFs[1] and obs_reached_goal[0] == True and obs_reached_goal[1] == False:
            current_obs_clf = CLFs[1]

        elif current_obs_clf != CLFs[0] and obs_reached_goal[1] == True and obs_reached_goal [0] == False:
            current_obs_clf = CLFs[0]

        if current_obs_clf == CLFs[0]:
            obs_V = obs_V1
            obs_L_f_V = np.nan # obs_L_f_V1
            obs_L_g_V = np.nan #  obs_L_g_V1

            obs_goal = obs_goal1
            obs_Lg_Lf_V1 = obs_Lg_Lf_V1
            obs_rhs_V = obs_rhs_V1

        elif current_obs_clf == CLFs[1]:
            obs_V = obs_V2
            obs_L_f_V = np.nan #  obs_L_f_V2
            obs_L_g_V = np.nan #  obs_L_g_V2

            obs_goal = obs_goal2
            obs_Lg_Lf_V1 = obs_Lg_Lf_V2
            obs_rhs_V = obs_rhs_V2

        obs_sol = solve_qp_cpu(obs_pos, obs_goal, obs_Lg_Lf_V, obs_rhs_V, np.zeros(obs_Lg_Lf_V.shape), np.zeros(obs_rhs_V.shape)) # no obstacle information requried 

        obs_u_sol = jnp.array([obs_sol.primal[0][:2]]).reshape(-1, 1)
        obs_u_opt = jnp.clip(obs_u_sol, -OBS_U_MAX.reshape(-1,1), OBS_U_MAX.reshape(-1,1)).flatten()
        
        obs_pos = obs_pos + dynamics.x_dot(obs_pos, obs_u_opt)*dt

        obs_traj.append(obs_pos)

        # ----------- Update Agent ------------

        V1, Lg_Lf_V1, rhs_V1, V2, Lg_Lf_V2, rhs_V2, grad_V1, grad_V2, grad_h_x, h, Lg_Lf_h, rhs_h = get_function_values(x_true, obs_pos, fixed_goal_clf1, fixed_goal_clf2)


        clf_values[0] = V1
        clf_values[1] = V2

        D1 = gauss_scale_factor*norm.pdf(h, loc=0.0, scale=gauss_scale_factor*0.4)*signed_prox_func(x_true, 
                clf=fixed_goal_clf1,
                grad_h = grad_h_x)
        
        D2 = gauss_scale_factor*norm.pdf(h, loc=0.0, scale=gauss_scale_factor*0.4)*signed_prox_func(x_true, 
                clf=fixed_goal_clf2,
                grad_h = grad_h_x)

        D_list.append([D1, D2])

        if V is None and L_f_V is None and L_g_V is None and similarity_angle is None:
            V = V1
            L_f_V = np.nan # L_f_V1
            L_g_V = np.nan # L_g_V1
            similarity_angle = D1

            Lg_Lf_V = Lg_Lf_V1
            rhs_V = rhs_V1
            current_goal = goal1

        if not reached_goal[0] and np.linalg.norm(x_true[:2] - goal1) <= goal_completion_threshold:
            reached_goal[0] = True
            logs.append(f"Reached goal 1 at {t:.3f} and x = {np.round(x_true, 3)}")

        if not reached_goal[1] and np.linalg.norm(x_true[:2] - goal2) <= goal_completion_threshold:
            reached_goal[1] = True
            logs.append(f"Reached goal 2 at {t:.3f} and x = {np.round(x_true, 3)}")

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
                    logs.append(f"[CBF/Sim_Ang] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_true, 3)}")
                else:
                    smallest_clf = np.argmin(clf_values)
                    if smallest_clf != clf_values[current_clf - 1] and not reached_goal[smallest_clf]:
                            current_clf = int(smallest_clf) + 1
                            goal_switches[k] = current_clf
                            logs.append(f"[Smallest_CLF] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_true, 3)}")

        if current_clf != CLFs[1] and reached_goal[0] == True and reached_goal[1] == False:
            current_clf = CLFs[1]

            goal_switches[k] = current_clf
            logs.append(f"[Compl] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_true, 3)}")

        elif current_clf != CLFs[0] and reached_goal[1] == True and reached_goal [0] == False:
            current_clf = CLFs[0]

            goal_switches[k] = current_clf
            logs.append(f"[Compl] Switched to CLF {current_clf} at t = {t:.3f} and x = {np.round(x_true, 3)}")

        # Update values according to selected CLF
        if current_clf == CLFs[0]:
            V = V1
            L_f_V = np.nan # L_f_V1
            L_g_V = np.nan # L_g_V1
            similarity_angle = D1
            grad_V_value = grad_V1

            Lg_Lf_V = Lg_Lf_V1
            rhs_V = rhs_V1
            current_goal = goal1

        elif current_clf == CLFs[1]:
            V = V2
            L_f_V = np.nan # L_f_V2
            L_g_V = np.nan # L_g_V2
            similarity_angle = D2
            grad_V_value = grad_V2

            Lg_Lf_V = Lg_Lf_V2
            rhs_V = rhs_V2
            current_goal = goal2

        grad_V_list.append(grad_V_value)
        grad_h_list.append(grad_h_x)
        
        sol = solve_qp_cpu(x_true, current_goal, Lg_Lf_V, rhs_V, Lg_Lf_h, rhs_h)

        u_sol = jnp.array([sol.primal[0][:2]]).reshape(-1, 1)
        u_opt = jnp.clip(u_sol, -U_MAX.reshape(-1,1), U_MAX.reshape(-1,1)).flatten()
        
        x_true = x_true + dynamics.x_dot(x_true, u_opt)*dt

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

    _, _, anim = animate_patrol(x_traj, obs_traj, goal1, goal2, goal_switches_list, safe_radius, case, goal_completion_threshold)

    exp_data = ExperimentData(
        state_traj=np.array(x_traj),
        goal1=goal1,
        goal2=goal2,
        goal_switches=goal_switches_list,
        obstacle=obs_traj[0],
        safe_radius=safe_radius,
        end_iter=end_iter,
        dt=dt,
        data=data,
        D_list=D_list,
        grad_h_list = grad_h_list,
        grad_V_list = grad_V_list
    )

    return exp_data, logs, anim

def main(case, output_dir = None, save=False):
    sim_params = patrolling_dubins_sim_params()
    exp_data, logs, anim = sim(sim_params, case)
    animate(anim, f"patrolling_traj_{case}", save, output_dir)   
    # generate_plots(exp_data, save, output_dir, plot=['traj', 'gradients_D'])
    sim_info(sim_params, logs, save, output_dir) 

if __name__ == "__main__":

    script_dir = os.path.dirname(os.path.abspath(__file__))

    case = "no_switch"
    output_dir = os.path.join(script_dir, "Patrolling_Results_fixed_frame", case)

    os.makedirs(output_dir, exist_ok=True)
        
    main(case, output_dir, save=False)