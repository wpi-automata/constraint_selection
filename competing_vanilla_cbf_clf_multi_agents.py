import numpy as np
from tqdm import tqdm
from functools import partial

import jax.numpy as jnp
from jax.scipy.stats import norm
from jax import jit, grad
from jaxopt import BoxOSQP as OSQP

from sim_setup import *
from deadlock_proximity import signed_prox_func

from plot_utils import ExperimentData, generate_plots, animate_competing_agents, sim_info, animate
import matplotlib.pyplot as plt

from controls import vanilla_cbf_circle as cbf
from controls import vanilla_clf as clf
from sensor import ubiased_noisy_sensor as sensor

from sim_utils import *

from Entities import Agent

np.set_printoptions(precision=3, suppress=True) # for printing np arrays with precision 3

def sim(sim_params, case):

    (
        dt, N, clf_slack_penalty, safe_radius,
        clf_gain, cbf_gain, U_MAX, m, var_dim,
        dynamics,
        min_dwell_time_threshold, last_switch_time,
        cbf_threshold, goal_completion_threshold,
        similarity_angle_threshold,
        x_true, u_opt, goal1, goal2, agent2_pos
    ) = (
        sim_params["dt"], sim_params["N"],
        sim_params["clf_slack_penalty"], sim_params["safe_radius"],
        sim_params["clf_gain"], sim_params["cbf_gain"],
        sim_params["U_MAX"], sim_params["m"], sim_params["var_dim"],
        sim_params["dynamics"],
        sim_params["min_dwell_time_threshold"], sim_params["last_switch_time"],
        sim_params["cbf_threshold"], sim_params["goal_completion_threshold"],
        sim_params["similarity_angle_threshold"],
        sim_params["x_true"], sim_params["u_opt"],
        sim_params["goal1"], sim_params["goal2"], sim_params["obstacle"],
    )

    # Define list of CLFs
    fixed_goal_clf1 = partial(clf, goal=goal1)
    fixed_goal_clf2 = partial(clf, goal=goal2)

    clf_list = [fixed_goal_clf1, fixed_goal_clf2]

    agent_list = [Agent(0, dt, x_true, dynamics, U_MAX, clf_list, min_dwell_time_threshold, similarity_angle_threshold, goal_completion_threshold),
                  Agent(1, dt, agent2_pos, dynamics, U_MAX, clf_list, min_dwell_time_threshold, similarity_angle_threshold, goal_completion_threshold)]

    logs = []
    grad_V_list = []
    grad_h_list = []
    D_list = []
    data = {}
    data["V1"] = []
    data["V2"] = []
    data["CBF"] = []

    gauss_scale_factor = 10
    solver = OSQP()

    agent_traj = []
    u_list = []

    # TODO: ADD GOAL-BASED TRAJECTORY SWITCHING FOR ANIMATION
    # TODO: CREATE SEPARATE CONTROL, GRADIENT PLOTS FOR EACH AGENT
    # TODO: FIX COS_SIM TRACKING ISSUE
    # TODO: ADD "NO_SWITCH" CONDITION
    # TODO: ADD BARRIER SWITCHING?

    # TODO: TEST WITH THREE AGENTS
    # TODO: ADD BATCH RANDOMIZATION BACK
    # TODO: ADD MILP-BASED GOAL ASSIGNMENT FOR AGENTS
    
    # -------------------------------------------------- Initialize agents --------------------------------------------------

    for agent in agent_list:
            conflict_data, clf_data_list, cbf_list = get_conflict_data(agent, agent_list, safe_radius, gauss_scale_factor)
            agent.cbf_list = cbf_list
            agent.clf_data_list = clf_data_list
            agent.update_current_clf(conflict_data, 0)

    # -------------------------------------------------- QP Function -----------------------------------------------------------

    def solve_qp(V, L_f_V, L_g_V, h_stack, L_f_h_stack, L_g_h_stack, u_max):
        # QP Matrices
        Q = jnp.eye(var_dim)
        Q = Q.at[-1, -1].set(2*clf_slack_penalty)

        c = jnp.zeros(3)  # No linear cost term (nominal control is accounted for in CLFs)

        h_stack     = jnp.concatenate([h_stack,     jnp.array([1.23], dtype=jnp.float32)])
        L_f_h_stack = jnp.concatenate([L_f_h_stack, jnp.array([0.45], dtype=jnp.float32)])
        L_g_h_stack = jnp.concatenate(
            [L_g_h_stack, jnp.array([[0.8, -2.1]], dtype=jnp.float32)],
            axis=0
        )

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
        return sol

    solve_qp_cpu = jit(solve_qp, backend='cpu')
    # solve_qp_cpu = solve_qp
    # -------------------------------------------------- Sim Loop -----------------------------------------------------------

    end_iter = N - 1 # In case the simulation DOESN'T exit early, end_iter will just fall back on the default value: the max number of iterations.

    # Simulation loop
    for k in tqdm(range(N), desc="Simulating"):
        t = k * dt

        # ----------- Update Agent 0 -----------

        current_agent_pos = []

        for agent in agent_list:
            if all(agent.clf_completion_list): # All goals completed
                 u_opt = jnp.zeros(agent.U_MAX.shape)
            else:
                # Update current clf
                conflict_data, clf_data_list, cbf_list = get_conflict_data(agent, agent_list, safe_radius, gauss_scale_factor)
                agent.cbf_list = cbf_list
                agent.clf_data_list = clf_data_list
                agent.update_current_clf(conflict_data, k)

                # Calculate control input
                h_stack, L_f_h_stack, L_g_h_stack = agent.get_cbf_list_arrays()
                sol = solve_qp_cpu(agent.V, agent.L_f_V, agent.L_g_V, h_stack, L_f_h_stack, L_g_h_stack, agent.U_MAX)
                u_sol = jnp.array([sol.primal[0][:2]]).reshape(-1, 1)
                u_opt = jnp.clip(u_sol, -agent.U_MAX.reshape(-1,1), agent.U_MAX.reshape(-1,1)).flatten()

            # Update agent position
            agent.pos = agent.pos + agent.x_dot(u_opt)*dt
            
            # Store traj and u for this agent
            current_agent_pos.append(agent.pos)

            if agent.id == 0:
                D_list.append([agent.cos_sim, agent.cos_sim])
                grad_V_list.append(agent.grad_V)
                grad_h_list.append(cbf_list[0]["grad_h"])
                u_list.append(u_opt)

        # Store for plotting
        agent_traj.append(current_agent_pos)

        data["V1"].append(fixed_goal_clf1(agent_list[0].pos))
        data["V2"].append(fixed_goal_clf2(agent_list[0].pos))
        data["CBF"].append(cbf(agent_list[0].pos, agent_list[1].pos, safe_radius))

        experiment_complete = True

        for agent in agent_list:
            experiment_complete = experiment_complete and all(agent.clf_completion_list) # check if all goals for this agent have been reached
            
        if experiment_complete:
            break

    goal_switches_list = sorted(
        [(goal_id, k) for k, goal_id in agent_list[0].goal_switches.items()],
        key=lambda x: x[1]  # sort by k
    )

    # Combine logs for all agents
    for agent in agent_list:
        logs = logs + agent.logs

    print(f"Agent 0 lowest clf {agent_list[0].lowest_CLF_id} at : {agent_list[0].lowest_CLF_value} and x = {agent_list[0].lowest_CLF_pos}")
    print(f"Agent 1 lowest clf {agent_list[1].lowest_CLF_id} at : {agent_list[1].lowest_CLF_value} and x = {agent_list[1].lowest_CLF_pos}")

    agent_traj_arr = jnp.array(agent_traj)

    _, _, anim = animate_competing_agents(agent_traj_arr[:, 0, :], agent_traj_arr[:, 1, :], goal1, goal2, goal_switches_list, safe_radius)

    exp_data = ExperimentData(
        x_traj=agent_traj_arr[:, 0, :],
        goal1=goal1,
        goal2=goal2,
        goal_switches=goal_switches_list,
        obstacle=agent_traj_arr[0, 1, :],
        safe_radius=safe_radius,
        end_iter=end_iter,
        dt=dt,
        data=data,
        D_list=D_list,
        grad_h_list = grad_h_list,
        grad_V_list = grad_V_list,
        u_opt_list = u_list
    )

    return exp_data, logs, anim

def main(case, save=False):
    sim_params = fixed_sim_params()
    exp_data, logs, anim = sim(sim_params, case)
    sim_info(sim_params, logs, save)
    animate(anim, f"multi_competing_agents_traj_{case}", save)   
    generate_plots(exp_data, save, plot=['controls', 'gradients_D'])

if __name__ == "__main__":
        main(case = "cos_sim", save=False)