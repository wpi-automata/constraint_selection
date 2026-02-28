from Sim.deadlock_proximity import signed_prox_func_grad_based
import jax, jax.numpy as jnp
from Core.controls import vanilla_cbf_circle as cbf
from Core.Entities import Agent
import time

def cbf_func(dynamics, pos, obstacle, safe_radius, cbf_gain):
    """
    This function wraps around a cbf function
    to be jitted for faster compilation.

    Args:
        dynamics (_type_): _description_
        pos (_type_): _description_
        obstacle (_type_): _description_
        safe_radius (_type_): _description_
    """
    def cbf_wrapped(x):
        return cbf(x, obstacle=obstacle, safe_radius=safe_radius)
    
    h = cbf_wrapped(pos)
    grad = jax.grad(cbf_wrapped)(pos)

    L_f_h = jnp.dot(grad, dynamics.f(pos))
    L_g_h = jnp.dot(grad, dynamics.g(pos))

    u_coeff_h = L_g_h
    rhs_h = L_f_h + cbf_gain * h

    return h, grad, u_coeff_h, rhs_h

cbf_func_jit = jax.jit(cbf_func, static_argnums=(0, 3), backend="cpu")

def _get_pdf_val(gauss_scale_factor, h):

    sigma = gauss_scale_factor * 0.4
    inv_norm = 1.0 / (jnp.sqrt(2 * jnp.pi) * sigma)

    return inv_norm * jnp.exp(-0.5 * (h / sigma) ** 2)

get_pdf_val_jit = jax.jit(_get_pdf_val, backend="cpu")

def combine_conflict_data(agent: Agent, agent_list, clf_dict, cbf_data_dict, gauss_scale_factor: float, timing=None):
    conflict_dict = {}

    for goal_id, data in clf_dict.items():
        conflict_dict[goal_id] = {}
        V = data["V"]
        rhs_V = data["rhs_V"]
        u_coeff_V = data["u_coeff_V"]
        grad_V = data["grad_V"]

        conflict_dict[goal_id]["V"] = V
        conflict_dict[goal_id]["rhs_V"] = rhs_V
        conflict_dict[goal_id]["u_coeff_V"] = u_coeff_V
        conflict_dict[goal_id]["grad_V"] = grad_V
        conflict_dict[goal_id]["cos_sim_dict"] = {}
        for CBF_id, data in cbf_data_dict.items():
            h = data["h"]
            grad_h = data["grad_h"]

            t0 = time.perf_counter()
            pdf_val = get_pdf_val_jit(gauss_scale_factor, h)
            if timing is not None:
                timing["norm_pdf"] = timing.get("norm_pdf", 0.0) + (time.perf_counter() - t0)

            t0 = time.perf_counter()
            prox = signed_prox_func_grad_based(agent.pos, grad_V, grad_h)
            if timing is not None:
                timing["signed_prox"] = timing.get("signed_prox", 0.0) + (time.perf_counter() - t0)

            t0 = time.perf_counter()
            D = gauss_scale_factor * pdf_val * prox
            if timing is not None:
                timing["combine_D"] = timing.get("combine_D", 0.0) + (time.perf_counter() - t0)

            if not all(agent_list[CBF_id].goal_completion_dict.values()): # Don't store this goal-other_agent conflict if other_agent has completed all it's goals (I.E., other agent is going to stay at this goal forever)
                conflict_dict[goal_id]["cos_sim_dict"][CBF_id] = D

    return conflict_dict

def get_conflict_dict(agent: Agent, agent_list: list[Agent],
                      safe_radius: float, gauss_scale_factor: float,
                      clf_gain: float, cbf_gain: float, eval_clf_func, 
                      timing=None):
    
    # Get CLF value and grad for each goal
    clf_dict = {} # V, its grads and its lie derivatives for clfs corresponding to all goals
    cbf_dict = {} # CBFs corresponding to all other agents and static obstacles
    
    t0 = time.perf_counter()
    for goal_id, clf_func in agent.goal_dict.items():
        V, grad_V, u_coeff_V, rhs_V = eval_clf_func(agent.pos, clf_func)
        clf_dict[goal_id] = {"V": V, "grad_V": grad_V, "u_coeff_V": u_coeff_V, "rhs_V": rhs_V}
    if timing is not None:
        timing["eval_clf_funcs"] = timing.get("eval_clf_funcs", 0.0) + (time.perf_counter() - t0)

    t0 = time.perf_counter()
    for other_agent in agent_list:
        if agent is not other_agent:
            h, grad_h, u_coeff_h, rhs_h = cbf_func_jit(agent.dynamics, agent.pos, other_agent.pos, safe_radius, cbf_gain)
            cbf_dict[other_agent.id] = {"h": h, "grad_h": grad_h, "u_coeff_h": u_coeff_h, "rhs_h": rhs_h}
    if timing is not None:
        timing["eval_cbf_funcs"] = timing.get("eval_cbf_funcs", 0.0) + (time.perf_counter() - t0)

    t0 = time.perf_counter()
    conflict_dict = combine_conflict_data(agent, agent_list, clf_dict, cbf_dict, gauss_scale_factor, timing=timing)
    if timing is not None:
        timing["combine_conflict_data"] = timing.get("combine_conflict_data", 0.0) + (time.perf_counter() - t0)

    return conflict_dict, clf_dict, cbf_dict
