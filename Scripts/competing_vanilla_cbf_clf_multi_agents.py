import os
import time
import gc

import numpy as np
from tqdm import tqdm
from functools import partial
import matplotlib
# matplotlib.use("Agg")

from jax import jit, numpy as jnp
from jaxopt import BoxOSQP as OSQP

from Core.Entities import Agent

from Sim.sim_setup import *
from Sim.sim_utils import *

from Plotting.plot_utils import generate_multi_agent_plots, animate_multi_agents, sim_info, animate

np.set_printoptions(precision=3, suppress=True) # for printing np arrays with precision 3

def sim(sim_params, case, return_anim = True, no_cbf = False, profile_time = False):

    (
        dt, N,
        clf_slack_penalty, safe_radius,
        clf_func, cbf_func, 
        eval_clf_func, eval_cbf_func,
        U_MAX, var_dim,
        dynamics,
        min_dwell_time_threshold,
        cbf_threshold, goal_completion_threshold,
        similarity_angle_threshold, u_opt,
        init_poses, goals, goal_assignments, time_delay,
        nominal_controller

    ) = (
        sim_params["dt"], sim_params["N"],
        sim_params["clf_slack_penalty"], sim_params["safe_radius"],
        sim_params["clf_func"], sim_params["cbf_func"],
        sim_params["eval_clf_func"], sim_params["eval_cbf_func"],
        sim_params["U_MAX"], sim_params["var_dim"],
        sim_params["dynamics"],
        sim_params["min_dwell_time_threshold"],
        sim_params["cbf_threshold"], sim_params["goal_completion_threshold"],
        sim_params["similarity_angle_threshold"], sim_params["u_opt"],
        sim_params["init_poses"], sim_params["goals"], sim_params["goal_assignments"], sim_params["time_delay"],
        sim_params["nominal_controller"]
    )

    agent_list = []

    for i, init_pose in enumerate(init_poses):
        agent_goal_dict = {}

        for goal_id in goal_assignments[i]:
            agent_goal_dict[goal_id+1] = partial(clf_func, goal=goals[goal_id])

        agent_list.append(Agent(i, dt, init_pose, dynamics, U_MAX,
                                agent_goal_dict, min_dwell_time_threshold,
                                similarity_angle_threshold,
                                goal_completion_threshold, cbf_threshold, case))
    logs = []
    sim_data = {}

    for agent in agent_list:
        sim_data[agent.id] = {
            "traj": [],
            "V_list_dict": {},
            "grad_V_list": [],
            "CBF_data_dict": {},
            "cos_sim_dict": {},
            "u_list": [],
            "goal_completion_threshold": goal_completion_threshold
        }

        for other_agent in agent_list:
            if agent is not other_agent:
                sim_data[agent.id]["CBF_data_dict"][other_agent.id] = {}
                sim_data[agent.id]["CBF_data_dict"][other_agent.id]["h_list"] = []
                sim_data[agent.id]["CBF_data_dict"][other_agent.id]["grad_h_list"] = []

        for goal_id in agent.goal_dict.keys():
            sim_data[agent.id]["V_list_dict"][goal_id] = [] 

            for other_agent in agent_list:
                if agent is not other_agent:
                    sim_data[agent.id]["cos_sim_dict"][f"{goal_id}_{other_agent.id}"] = []

    gauss_scale_factor = 10
    solver = OSQP()

    # TODO: ACCOMODATE 1 AGENT (h_stack IS 0 WITH NO OTHER AGENT)    
    # TODO: ADD BARRIER SWITCHING?
    # TODO: ADD MILP-BASED GOAL ASSIGNMENT FOR AGENTS
    
    # -------------------------------------------------- Initialize agents --------------------------------------------------

    for agent in agent_list:
            conflict_dict, clf_dict, cbf_dict = get_conflict_dict(agent, agent_list, gauss_scale_factor, eval_clf_func, cbf_func, eval_cbf_func)
            agent.cbf_dict = cbf_dict
            agent.clf_data_dict = clf_dict
            agent.update_current_clf(conflict_dict, 0)

    # -------------------------------------------------- QP Function -----------------------------------------------------------

    # def solve_qp(V, L_f_V, L_g_V, h_stack, L_f_h_stack, L_g_h_stack, u_max):
    def solve_qp(state, goal, rhs_V, u_coeff_V, rhs_h_stack, u_coeff_h_stack, u_max, vd):
        """
        This term solves a CLF-nCBF QP (1 CLF constraint, n CBF constraints)

        Note: This function is compatible with both 1st and 2nd order CBFs and
        CLFs.

        1st order CBF: -Lgh*u <= L_f_h + cbf_gain * h
        2nd order CBF: -LgLfh*u <= -cbf_gain*[alpha1 alpha2].T @ [Lfh h] + Lf^2h

        Both 1st and 2nd order CBF conditions can be represented as: 

                              -u_coeff_h * u <= rhs_h

        For multiple CBFs, this simply becomes:

                        -u_coeff_h_stack * u <= rhs_h_stack

        Similarly, the CLF QP can be represented as:

                            u_coeff_V * u <= rhs_V

        Args:
            rhs_V (jnp.ndarray): Right-hand-side of CLF constraint.
            u_coeff_V (jnp.ndarray): u coeff for CLF
            u_coeff_h_stack (jnp.ndarray): Stacked u_coeff's for all CBFs
            rhs_h_stack (jnp.ndarray): Stacked RHS values for CBF constraints. 
            u_max (jnp.ndarray): Max control bounds.

        Returns:
            jnp.array: Returns the optimal control vector that respects all
                       constraints, if feasible. It is gauranteed to be within
                       +- u_max.
        """
        # QP Matrices
        Q = jnp.eye(var_dim)
        Q = Q.at[-1, -1].set(2*clf_slack_penalty)

        c = jnp.zeros(var_dim) # for no u_nom, set linear cost to zero

        A_rows = []
        u_rows = []
        l_rows = []

        # CLF
        if nominal_controller is None:
            A_rows.append(jnp.concatenate((u_coeff_V, jnp.array([-1.0])))[None, :])
            u_rows.append((rhs_V).squeeze())
            l_rows.append(-jnp.inf)
        else:
            u_nom = nominal_controller(state, goal)
            c = jnp.append(-2.0*u_nom.flatten(), 0.0) 

        # CBFs
        A_rows.append(jnp.hstack([-u_coeff_h_stack, jnp.zeros(((u_coeff_h_stack.shape)[0], 1))]))
        u_rows.append((rhs_h_stack).squeeze())
        l_rows.append(-jnp.inf * jnp.ones(rhs_h_stack.shape))

        # Control constraints and slack
        A_rows.append(jnp.eye(var_dim))
        u_rows.append(jnp.hstack([u_max, jnp.inf]))
        l_rows.append(jnp.hstack([-u_max, 0.0]))

        A = jnp.vstack(A_rows)
        u = jnp.hstack(u_rows)
        l = jnp.hstack(l_rows)

        sol = solver.run(params_obj=(Q, c), params_eq=A, params_ineq=(l, u)).params

        u_sol = jnp.array([sol.primal[0][:(var_dim-1)]]).reshape(-1, 1)
        u_opt = jnp.clip(u_sol, -u_max.reshape(-1,1), u_max.reshape(-1,1)).flatten()

        return u_opt

    solve_qp_cpu = jit(solve_qp, backend='cpu')
    # -------------------------------------------------- Sim Loop -----------------------------------------------------------
    
    completion_iter = -1

    # --- manual profiling accumulators ---
    t_check_done = 0.0
    t_get_conflict = 0.0
    t_update_clf = 0.0
    t_cbf_arrays = 0.0
    t_solve_qp = 0.0
    t_log_cbf = 0.0
    t_log_cos = 0.0
    t_log_state = 0.0
    t_step = 0.0
    t_complete_check = 0.0

    timing = {}

    # Simulation loop
    for k in tqdm(range(N), desc="Simulating"):
        current_agent_pos = []

        for agent in agent_list:
            # t0 = time.perf_counter()
            done = all(agent.goal_completion_dict.values())  # All goals completed?
            # t_check_done += time.perf_counter() - t0

            if done:
                # u_opt = jnp.zeros(agent.U_MAX.shape)
                vd = 0.0
                u_opt = nominal_controller(agent.pos, goals[agent.current_clf - 1], vd)
                # solve_qp_cpu(agent.pos, goals[agent.current_clf - 1],
                #                     0.0, jnp.zeros(agent.u_coeff_V.shape),
                #                     0.0, jnp.zeros(u_coeff_h_stack.shape),
                #                     agent.U_MAX,
                #                     vd)
            else:
                vd = None
                # t0 = time.perf_counter()
                conflict_dict, clf_data_list, cbf_dict = get_conflict_dict(agent, agent_list, gauss_scale_factor, eval_clf_func, cbf_func, eval_cbf_func, timing=timing)
                # t_get_conflict += time.perf_counter() - t0

                agent.cbf_dict = cbf_dict
                agent.clf_data_list = clf_data_list

                # t0 = time.perf_counter()
                agent.update_current_clf(conflict_dict, k)
                # t_update_clf += time.perf_counter() - t0

                # t0 = time.perf_counter()
                if no_cbf:
                    rhs_h_stack = jnp.zeros(len(agent_list)-1,)
                    u_coeff_h_stack = jnp.zeros((len(agent_list)-1, agent_list[0].dynamics.g_matrix.shape[1]))
                else:
                    _, rhs_h_stack, u_coeff_h_stack = agent.get_cbf_arrays()
                # t_cbf_arrays += time.perf_counter() - t0

                # t0 = time.perf_counter()
                u_opt = solve_qp_cpu(agent.pos, goals[agent.current_clf - 1], agent.rhs_V, agent.u_coeff_V, rhs_h_stack, u_coeff_h_stack, agent.U_MAX, vd)
                # t_solve_qp += time.perf_counter() - t0

                # t0 = time.perf_counter()
                for cbf_id, data in cbf_dict.items():
                    sim_data[agent.id]["CBF_data_dict"][cbf_id]["h_list"].append(data["h"])
                    sim_data[agent.id]["CBF_data_dict"][cbf_id]["grad_h_list"].append(data["grad_h"])
                # t_log_cbf += time.perf_counter() - t0

                # t0 = time.perf_counter()
                for goal_id in agent.goal_dict.keys():
                    for other_agent_id in conflict_dict[goal_id]["cos_sim_dict"].keys():
                        sim_data[agent.id]["cos_sim_dict"][f"{goal_id}_{other_agent_id}"].append(conflict_dict[goal_id]["cos_sim_dict"][other_agent_id])
                # t_log_cos += time.perf_counter() - t0

                if time_delay != 0 and (k - agent.last_goal_completion_iter <= time_delay):
                    u_opt = jnp.zeros(agent.U_MAX.shape)
                    agent.logs.append(f"[Stopped] at {k}")

            # t0 = time.perf_counter()
            sim_data[agent.id]["traj"].append(agent.pos)
            sim_data[agent.id]["u_list"].append(u_opt)
            sim_data[agent.id]["grad_V_list"].append(agent.grad_V)

            for goal_id, func in agent.goal_dict.items():
                sim_data[agent.id]["V_list_dict"][goal_id].append(func(agent.pos))
            # t_log_state += time.perf_counter() - t0

            # t0 = time.perf_counter()
            
            # if done:
            #     agent.pos = agent.pos
            # else:
            #     agent.pos = agent.pos + agent.x_dot(u_opt)*dt
            agent.pos = agent.pos + agent.x_dot(u_opt)*dt

            # t_step += time.perf_counter() - t0

            current_agent_pos.append(agent.pos)

        # t0 = time.perf_counter()
        experiment_complete = True
        for agent in agent_list:
            experiment_complete = experiment_complete and all(agent.goal_completion_dict.values())
        # t_complete_check += time.perf_counter() - t0

        if experiment_complete:
            completion_iter = k
            break

    # # --- print timing summary ---
    # parts = [
    #     ("check_done", t_check_done),
    #     ("get_conflict_dict", t_get_conflict),
    #     ("update_current_clf", t_update_clf),
    #     ("cbf_arrays", t_cbf_arrays),
    #     ("solve_qp_cpu", t_solve_qp),
    #     ("log_cbf", t_log_cbf),
    #     ("log_cos", t_log_cos),
    #     ("log_state", t_log_state),
    #     ("dynamics_step", t_step),
    #     ("complete_check", t_complete_check),
    # ]
    # total = sum(v for _, v in parts) + 1e-12

    # if profile_time:
    #     for name, v in sorted(parts, key=lambda kv: kv[1], reverse=True):
    #         print(f"{name:18s}: {v:9.3f} s  ({100.0 * v / total:5.1f}%)")
    #     print(f"{'TOTAL':18s}: {total:9.3f} s")

    #     total = sum(timing.values()) + 1e-12
    #     for k, v in sorted(timing.items(), key=lambda kv: kv[1], reverse=True):
    #         print(f"{k:22s} {v:9.3f}s ({100*v/total:5.1f}%)")
    #     print(f"{'TOTAL':22s} {total:9.3f}s")

    # Combine logs for all agents
    for agent in agent_list:
        if agent.completion_iter == jnp.inf:
            agent.completion_iter = N - 1
        logs = logs + agent.logs

    logs.append(f"[Sim Completion] at k = {completion_iter}")

    anim = None

    if return_anim:
        _, _, anim = animate_multi_agents(agent_list,
                                            goals,
                                            safe_radius,
                                            sim_data,
                                            goal_completion_threshold)

    return agent_list, sim_data, goals, logs, anim

def batch(indices, case="cos_sim", no_cbf = False):
    base_dir = os.path.join(os.getcwd(), "Test_Mixed_Dubins_Proportional_Controller")
    os.makedirs(base_dir, exist_ok=True)

    save = True

    # tqdm progress bar over all experiments
    for i in tqdm(indices, desc="Randomized experiments", unit="exp"):
        
        sim_params = randomized_multi_agent_sim_params(i)
        agent_list, sim_data, goals, logs, anim = sim(sim_params, case, return_anim=True, no_cbf=no_cbf)

        gc.collect()

        # Prepare output folder
        exp_dir = os.path.join(base_dir, "batch", case, str(i))
        os.makedirs(exp_dir, exist_ok=True)

        # Generate and save logs and plots
        sim_info(sim_params, logs, save, output_dir=exp_dir)
        animate(anim, f"multi_competing_agents_traj_{case}", save, output_dir=exp_dir)
        generate_multi_agent_plots(agent_list, sim_data, goals, save, output_dir=exp_dir)

        tqdm.write(f"Saved results for experiment {i} → {exp_dir}")

    print(f"\nAll {len(indices)} experiments completed. Results saved in {base_dir}")

def main(case, save=False, no_cbf = False, time_delay=False):
    sim_params = fixed_multi_sim_params()
    agent_list, sim_data, goals, logs, anim = sim(sim_params, case, no_cbf)
    sim_info(sim_params, logs, save)
    # animate(anim, f"multi_competing_agents_traj_{case}", save)   
    # generate_multi_agent_plots(agent_list, sim_data, goals, save)

if __name__ == "__main__":
    RUN_BATCH = True  # set False to run single experiment

    case_list = ["cos_sim_best"]#, "no_switch"] # ["cos_sim_mean", "no_switch", "cos_sim_best"]
    no_cbf = False

    indices = range(0, 1)
    # indices = [281, 282, 284, 286, 287, 289, 293, 294, 295, 299, 300, 302, 304, 305, 322, 324, 325, 328, 332, 334, 337, 338, 339, 341, 343, 346, 352, 359, 361, 362, 365, 366, 370, 371, 372, 375, 376, 378, 388, 389, 390, 391, 393, 396, 397, 399, 403, 404, 405, 408, 409, 411, 413, 416, 418, 419, 423, 424, 425, 428, 429, 432, 435, 439, 443, 447, 450, 452, 453, 454, 455, 457, 458, 464, 465, 469, 474, 479, 482, 483, 490, 492, 493]
    
    if RUN_BATCH:
        for case in case_list:
            print(f"------ Case ------- {case}")
            batch(indices, case=case, no_cbf=no_cbf) # no_switch, barrier, cos_sim, mixed
    else:
        main(case = "cos_sim_best", save=False, no_cbf=no_cbf)