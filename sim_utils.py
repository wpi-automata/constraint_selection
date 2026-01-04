from deadlock_proximity import signed_prox_func_grad_based
from jax.scipy.stats import norm
from functools import partial
from controls import vanilla_cbf_circle as cbf
from Entities import Agent

def combine_conflict_data(agent: Agent, clf_dict, cbf_data_dict, gauss_scale_factor: float):
    """
    Returns list of dicts:
      {"D": D_ij, "V": V_i, "clf_id": <from clf_list>, "cbf_id": <from cbf_list>}
    where each entry corresponds to a (CLF_i, CBF_j) pair.
    """
    conflict_dict = {}

    for goal_id, data in clf_dict.items():

        conflict_dict[goal_id] = {}
        
        V = data["V"]
        L_f_V = data["L_f_V"]
        L_g_V = data["L_g_V"]
        grad_V = data["grad_V"]

        conflict_dict[goal_id]["V"] = V
        conflict_dict[goal_id]["L_f_V"] = L_f_V
        conflict_dict[goal_id]["L_g_V"] = L_g_V
        conflict_dict[goal_id]["grad_V"] = grad_V

        conflict_dict[goal_id]["cos_sim_dict"] = {}
    
        for CBF_id, data in cbf_data_dict.items():
            h = data["h"]
            grad_h = data["grad_h"]

            D = (
                gauss_scale_factor
                * norm.pdf(h, loc=0.0, scale=gauss_scale_factor * 0.4)
                * signed_prox_func_grad_based(agent.pos, grad_V, grad_h)
            )

            conflict_dict[goal_id]["cos_sim_dict"][CBF_id] = D

    return conflict_dict

def get_conflict_dict(agent: Agent, agent_list: list[Agent], safe_radius: float, gauss_scale_factor: float):

    # Get CLF value and grad for each goal
    clf_dict = {} # V, its grads and its lie derivatives for clfs corresponding to all goals
    cbf_dict = {} # CBFs corresponding to all other agents and static obstacles
    
    for goal_id, clf_func in agent.goal_dict.items():
        V, grad_V, L_f_V, L_g_V = agent.eval_func(agent.pos, clf_func)
        clf_dict[goal_id] = {"V": V, "grad_V": grad_V, "L_f_V": L_f_V, "L_g_V": L_g_V}

    for other_agent in agent_list:
        if agent is not other_agent:
            cbf_func = partial(cbf, obstacle = other_agent.pos, safe_radius = safe_radius)
            h, grad_h, L_f_h, L_g_h = agent.eval_func(agent.pos, cbf_func)
            cbf_dict[other_agent.id] =  {"h": h, "grad_h": grad_h, "L_f_h": L_f_h, "L_g_h": L_g_h}

    conflict_dict = combine_conflict_data(agent, clf_dict, cbf_dict, gauss_scale_factor)

    return conflict_dict, clf_dict, cbf_dict