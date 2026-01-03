from deadlock_proximity import signed_prox_func_grad_based
from jax.scipy.stats import norm
from functools import partial
from controls import vanilla_cbf_circle as cbf
from Entities import Agent

def combine_conflict_data(agent: Agent, clf_dict, cbf_list, gauss_scale_factor: float):
    """
    Returns list of dicts:
      {"D": D_ij, "V": V_i, "clf_id": <from clf_list>, "cbf_id": <from cbf_list>}
    where each entry corresponds to a (CLF_i, CBF_j) pair.
    """
    dv_list = []

    for goal_id, data in clf_dict.items():
        
        clf_id = goal_id
        V = data["V"]
        L_f_V = data["L_f_V"]
        L_g_V = data["L_g_V"]
        grad_V = data["grad_V"]
        

        for cbf_item in cbf_list:
            h = cbf_item["h"]
            grad_h = cbf_item["grad_h"]
            cbf_id = cbf_item["id"]

            D = (
                gauss_scale_factor
                * norm.pdf(h, loc=0.0, scale=gauss_scale_factor * 0.4)
                * signed_prox_func_grad_based(agent.pos, grad_V, grad_h)
            )
            
            dv_list.append({"D": D, "V": V, "L_f_V": L_f_V, "L_g_V": L_g_V, "clf_id": clf_id, "cbf_id": cbf_id, "grad_V": grad_V})

    return dv_list

def get_conflict_data(agent: Agent, agent_list: list[Agent], safe_radius: float, gauss_scale_factor: float):

    # Get CLF value and grad for each goal
    clf_dict = {} # V, its grads and its lie derivatives for clfs corresponding to all goals
    cbf_list = [] # CBFs corresponding to all other agents and static obstacles
    
    for goal_id, clf_func in agent.goal_dict.items():
        V, grad_V, L_f_V, L_g_V = agent.eval_func(agent.pos, clf_func)
        clf_dict[goal_id] = {"V": V, "grad_V": grad_V, "L_f_V": L_f_V, "L_g_V": L_g_V}

    for other_agent in agent_list:
        if agent is not other_agent:
            cbf_func = partial(cbf, obstacle = other_agent.pos, safe_radius = safe_radius)
            h, grad_h, L_f_h, L_g_h = agent.eval_func(agent.pos, cbf_func)
            cbf_list.append({"id": agent.id, "h": h, "grad_h": grad_h, "L_f_h": L_f_h, "L_g_h": L_g_h})

    conflict_list = combine_conflict_data(agent, clf_dict, cbf_list, gauss_scale_factor)

    return conflict_list, clf_dict, cbf_list