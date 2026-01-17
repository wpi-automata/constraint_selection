import os

import numpy as np
from tqdm import tqdm
from functools import partial

import jax.numpy as jnp
from jax import jit
from jaxopt import BoxOSQP as OSQP

from sim_setup import *

from plot_utils import generate_multi_agent_plots, animate_multi_agents, sim_info, animate
from controls import vanilla_clf as clf

from sim_utils import *

from Entities import Agent

import matplotlib

import time

np.set_printoptions(precision=3, suppress=True) # for printing np arrays with precision 3

def sim(sim_params, case, no_cbf = False, profile_time = False):

    (
        dt, N, clf_slack_penalty, safe_radius,
        clf_gain, cbf_gain, U_MAX, var_dim,
        dynamics,
        min_dwell_time_threshold,
        cbf_threshold, goal_completion_threshold,
        similarity_angle_threshold, u_opt,
        init_poses, goals, goal_assignments, time_delay

    ) = (
        sim_params["dt"], sim_params["N"],
        sim_params["clf_slack_penalty"], sim_params["safe_radius"],
        sim_params["clf_gain"], sim_params["cbf_gain"],
        sim_params["U_MAX"], sim_params["var_dim"],
        sim_params["dynamics"],
        sim_params["min_dwell_time_threshold"],
        sim_params["cbf_threshold"], sim_params["goal_completion_threshold"],
        sim_params["similarity_angle_threshold"], sim_params["u_opt"],
        sim_params["init_poses"], sim_params["goals"],
        sim_params["goal_assignments"],
        sim_params["time_delay"]
    )

    agent_list = []

    for i, init_pose in enumerate(init_poses):
        agent_goal_dict = {}

        for goal_id in goal_assignments[i]:
            agent_goal_dict[goal_id+1] = partial(clf, goal=goals[goal_id])

        agent_list.append(Agent(i, dt, init_pose, dynamics, U_MAX, agent_goal_dict, min_dwell_time_threshold, similarity_angle_threshold, goal_completion_threshold, cbf_threshold, case))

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
            conflict_dict, clf_dict, cbf_dict = get_conflict_dict(agent, agent_list, safe_radius, gauss_scale_factor)
            agent.cbf_dict = cbf_dict
            agent.clf_data_dict = clf_dict
            agent.update_current_clf(conflict_dict, 0)

    # -------------------------------------------------- QP Function -----------------------------------------------------------

    def solve_qp(V, L_f_V, L_g_V, h_stack, L_f_h_stack, L_g_h_stack, u_max):
        # QP Matrices
        Q = jnp.eye(var_dim)
        Q = Q.at[-1, -1].set(2*clf_slack_penalty)

        c = jnp.zeros(3)  # No linear cost term (nominal control is accounted for in CLFs)

        A = jnp.vstack([
            jnp.concatenate((L_g_V, jnp.array([-1.0])))[None, :],
            jnp.hstack([-L_g_h_stack, jnp.zeros(((L_g_h_stack.shape)[0], 1))]),
            jnp.eye(var_dim)
        ])
    
        u = jnp.hstack([
            (-L_f_V - clf_gain * V).squeeze(),
            (L_f_h_stack + cbf_gain * h_stack).squeeze(), # CBF constraint
            u_max, 
            jnp.inf # no upper limit on slack
        ])

        l = jnp.hstack([
            -jnp.inf, # No lower limit on CLF condition
            -jnp.inf*jnp.ones(h_stack.shape), # No lower limit on CBF condition
            -u_max,
            0.0 # slack can't be negative
        ])

        sol = solver.run(params_obj=(Q, c), params_eq=A, params_ineq=(l, u)).params

        u_sol = jnp.array([sol.primal[0][:2]]).reshape(-1, 1)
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
            t0 = time.perf_counter()
            done = all(agent.goal_completion_dict.values())  # All goals completed?
            t_check_done += time.perf_counter() - t0

            if done:
                u_opt = jnp.zeros(agent.U_MAX.shape)
            else:
                t0 = time.perf_counter()
                conflict_dict, clf_data_list, cbf_dict = get_conflict_dict(agent, agent_list, safe_radius, gauss_scale_factor, timing=timing)
                t_get_conflict += time.perf_counter() - t0

                agent.cbf_dict = cbf_dict
                agent.clf_data_list = clf_data_list

                t0 = time.perf_counter()
                agent.update_current_clf(conflict_dict, k)
                t_update_clf += time.perf_counter() - t0

                t0 = time.perf_counter()
                if no_cbf:
                    h_stack = jnp.zeros(len(agent_list)-1,)
                    L_f_h_stack = jnp.zeros(len(agent_list)-1,)
                    L_g_h_stack = jnp.zeros((len(agent_list)-1, agent_list[0].dynamics.g_matrix.shape[1]))
                else:
                    h_stack, L_f_h_stack, L_g_h_stack = agent.get_cbf_arrays()
                t_cbf_arrays += time.perf_counter() - t0

                t0 = time.perf_counter()
                u_opt = solve_qp_cpu(agent.V, agent.L_f_V, agent.L_g_V, h_stack, L_f_h_stack, L_g_h_stack, agent.U_MAX)
                t_solve_qp += time.perf_counter() - t0

                t0 = time.perf_counter()
                for cbf_id, data in cbf_dict.items():
                    sim_data[agent.id]["CBF_data_dict"][cbf_id]["h_list"].append(data["h"])
                    sim_data[agent.id]["CBF_data_dict"][cbf_id]["grad_h_list"].append(data["grad_h"])
                t_log_cbf += time.perf_counter() - t0

                t0 = time.perf_counter()
                for goal_id in agent.goal_dict.keys():
                    for other_agent_id in conflict_dict[goal_id]["cos_sim_dict"].keys():
                        sim_data[agent.id]["cos_sim_dict"][f"{goal_id}_{other_agent_id}"].append(conflict_dict[goal_id]["cos_sim_dict"][other_agent_id])
                t_log_cos += time.perf_counter() - t0

                if time_delay != 0 and (k - agent.last_goal_completion_iter <= time_delay):
                    u_opt = jnp.zeros(agent.U_MAX.shape)
                    agent.logs.append(f"[Stopped] at {k}")

            t0 = time.perf_counter()
            sim_data[agent.id]["traj"].append(agent.pos)
            sim_data[agent.id]["u_list"].append(u_opt)
            sim_data[agent.id]["grad_V_list"].append(agent.grad_V)

            for goal_id, func in agent.goal_dict.items():
                sim_data[agent.id]["V_list_dict"][goal_id].append(func(agent.pos))
            t_log_state += time.perf_counter() - t0

            t0 = time.perf_counter()
            agent.pos = agent.pos + agent.x_dot(u_opt)*dt
            t_step += time.perf_counter() - t0

            current_agent_pos.append(agent.pos)

        t0 = time.perf_counter()
        experiment_complete = True
        for agent in agent_list:
            experiment_complete = experiment_complete and all(agent.goal_completion_dict.values())
        t_complete_check += time.perf_counter() - t0

        if experiment_complete:
            completion_iter = k
            break

    # --- print timing summary ---
    parts = [
        ("check_done", t_check_done),
        ("get_conflict_dict", t_get_conflict),
        ("update_current_clf", t_update_clf),
        ("cbf_arrays", t_cbf_arrays),
        ("solve_qp_cpu", t_solve_qp),
        ("log_cbf", t_log_cbf),
        ("log_cos", t_log_cos),
        ("log_state", t_log_state),
        ("dynamics_step", t_step),
        ("complete_check", t_complete_check),
    ]
    total = sum(v for _, v in parts) + 1e-12

    if profile_time:
        for name, v in sorted(parts, key=lambda kv: kv[1], reverse=True):
            print(f"{name:18s}: {v:9.3f} s  ({100.0 * v / total:5.1f}%)")
        print(f"{'TOTAL':18s}: {total:9.3f} s")

        total = sum(timing.values()) + 1e-12
        for k, v in sorted(timing.items(), key=lambda kv: kv[1], reverse=True):
            print(f"{k:22s} {v:9.3f}s ({100*v/total:5.1f}%)")
        print(f"{'TOTAL':22s} {total:9.3f}s")

    # Combine logs for all agents
    for agent in agent_list:
        if agent.completion_iter == jnp.inf:
            agent.completion_iter = N - 1
        logs = logs + agent.logs

    logs.append(f"[Sim Completion] at k = {completion_iter}")

    _, _, anim = animate_multi_agents(agent_list,
                                          goals,
                                          safe_radius,
                                          sim_data,
                                          goal_completion_threshold)

    return agent_list, sim_data, goals, logs, anim

def batch(start_idx = 25, end_idx = 50, case="cos_sim", no_cbf = False):
    base_dir = os.path.join(os.getcwd(), "Results")
    os.makedirs(base_dir, exist_ok=True)

    save = True
    matplotlib.use("Agg") # Non-interactive

    # tqdm progress bar over all experiments
    for i in tqdm(range(start_idx, end_idx), desc="Randomized experiments", unit="exp"):
        
        sim_params = randomized_multi_agent_sim_params(i)
        agent_list, sim_data, goals, logs, anim = sim(sim_params, case, no_cbf)

        # Prepare output folder
        exp_dir = os.path.join(base_dir, "batch", case, str(i))
        os.makedirs(exp_dir, exist_ok=True)

        # Generate and save logs and plots
        sim_info(sim_params, logs, save, output_dir=exp_dir)
        # animate(anim, f"multi_competing_agents_traj_{case}", save, output_dir=exp_dir)
        # generate_multi_agent_plots(agent_list, sim_data, goals, save, output_dir=exp_dir)

        tqdm.write(f"Saved results for experiment {i} → {exp_dir}")

    print(f"\nAll {end_idx-start_idx} experiments completed. Results saved in {base_dir}")

def main(case, save=False, no_cbf = False, time_delay=False):
    sim_params = fixed_multi_sim_params()
    agent_list, sim_data, goals, logs, anim = sim(sim_params, case, no_cbf)
    # sim_info(sim_params, logs, save)
    # animate(anim, f"multi_competing_agents_traj_{case}", save)   
    # generate_multi_agent_plots(agent_list, sim_data, goals, save)

if __name__ == "__main__":
    RUN_BATCH = False  # set False to run single experiment

    # case_list = ["cos_sim_mean", "no_switch", "cos_sim_best"]
    case_list = ["cos_sim_best"]
    no_cbf = False

    if RUN_BATCH:
        for case in case_list:
            print(f"------- Case ------- {case}")
            batch(start_idx = 0, end_idx = 71, case=case, no_cbf=no_cbf) # no_switch, barrier, cos_sim, mixed
    else:
        main(case = "cos_sim_best", save=False, no_cbf=no_cbf)