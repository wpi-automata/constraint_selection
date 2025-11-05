from jax import jit, grad
import jax.numpy as jnp
from functools import partial

# @jit
def scaled_projection_func(v):
    """
    v: any vector
    """

    norm_squared = jnp.linalg.norm(v, ord=2)**2
    return norm_squared * jnp.eye(len(v)) - v @ v.T

# @jit
def prox_func(x, Q, clf, f, g, grad_h):
    """
    Calculates collinearity between f, G∇V(x, Q) and G(x)∇h(x)

    Args:
        x (jnp.array): State vector
        Q (jnp.array)): Rotation Matrix
        clf (functools.partial): clf function
        f (jnp.array): drift vector
        g (jnp.array): control matrix
        grad_h (float): value of ∇h(x)

    Returns:
        float: value (>=0) measures collinearity. Closer to 0 -> more collinear
    """

    grad_clf = grad(clf) # Gradient of original CLF wrt state
    grad_V = Q.T @ grad_clf(Q @ x) # gradient of extended CLF wrt state: see para below eq 23 in "Control Barrier Function-Based Quadratic  Programs Introduce Undesirable  Asymptotically Stable Equilibria"

    G = g@g.T
    
    P_f = scaled_projection_func(f)
    P_G_del_h = scaled_projection_func(G @ grad_h)

    D = 0.5 * grad_V.T @ G @ (P_f + P_G_del_h) @ G @ grad_V

    return D




