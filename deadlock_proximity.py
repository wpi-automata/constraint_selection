from jax import jit, grad
import jax.numpy as jnp
from functools import partial


def scaled_projection_func(v):
    """
    v: any vector
    """

    norm_squared = jnp.linalg.norm(v, ord=2) 
    return norm_squared * jnp.eye(len(v)) - v @ v.T


def generic_extended_clf_func(x, Q, clf):
    """
    Returns CLF value based on x and rotated matrix Q

    Args:
        x (jnp.array): state vector
        Q (jnp.array): rotation matrix
    """

    V = clf(Q @ x)

    return V

def prox_func(x, Q, clf, f, g, grad_h):
    """
    Function that calculates proximity to deadlock

    Args:
        x (_type_): state vector
        Q (_type_): rotation matrix
    """

    grad_clf = grad(clf) # Gradient of original CLF wrt state
    grad_V = Q.T @ grad_clf(Q @ x) # gradient of extended CLF wrt state: see para below eq 23 in "Control Barrier Function-Based Quadratic  Programs Introduce Undesirable  Asymptotically Stable Equilibria"

    G = g@g.T
    
    P_f = scaled_projection_func(f)
    P_G_del_h = scaled_projection_func(G @ grad_h)

    D = 0.5 * grad_V.T @ G @ (P_f + P_G_del_h) @ G @ grad_V

    return D




