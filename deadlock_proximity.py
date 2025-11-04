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

def D_func(x, Q, clf, f, g, grad_h):
    """
    Implements Equation (24) from the paper:
        D(x, Q) = 0.5 * V(x, Q)^T G^T (P_f + P_{G∇h}) G V(x, Q)
    
    Args:
        x:        jnp.ndarray, shape (n,)
        Q:        jnp.ndarray, shape (n,n) rotation matrix (element of SO(n))
        clf:      function handle, scalar CLF: R^n -> R (e.g., vanilla_clf)
        f:        function handle, drift dynamics f(x): R^n -> R^n
        g:        function handle, control matrix g(x): R^n -> R^{n×n}
        grad_h:   function handle, returns ∇h(x): R^n -> R^n
    
    Returns:
        D: scalar (jnp.ndarray, shape ())
    """
    # Gradient of the reference CLF V_r
    grad_Vr = grad(clf)

    # Extended CLF gradient (using rotation Q)
    x_rot = Q @ x
    VxQ = Q.T @ grad_Vr(x_rot)  # ∇_x V(x,Q)

    # Compute f(x) and G(x)
    fx = f
    Gx = g
    grad_hx = grad_h

    # Scaled orthogonal projections
    Pf = scaled_projection_func(fx)
    PGvh = scaled_projection_func(Gx @ grad_hx)

    # Equation (24)
    D_val = 0.5 * (VxQ.T @ Gx.T @ (Pf + PGvh) @ Gx @ VxQ)
    return jnp.squeeze(D_val)


def prox_func(x, Q, clf, f, g, grad_h):
    """
    Function that calculates proximity to deadlock

    Args:
        x (_type_): state vector
        Q (_type_): rotation matrix
    """

    d_val = D_func(x, Q, clf, f, g, grad_h)

    extended_clf_func = partial(generic_extended_clf_func, Q=Q, clf=clf)

    grad_V = grad(extended_clf_func, argnums=0) # ∇ V(x, Q)
    G = g@g.T
    
    P_f = scaled_projection_func(f)
    P_G_del_h = scaled_projection_func(G @ grad_h)

    D = 0.5 * grad_V(x).T @ G @ (P_f + P_G_del_h) @ G @ grad_V(x)

    return d_val




