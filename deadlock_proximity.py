from jax import jit, grad
import jax.numpy as jnp

def scaled_projection_func(v):
    """
    v: any vector
    """

    norm_squared = jnp.dot(v, v) # same as square of l2 norm

    # PITFALL: outer(v, v) is originally defined as v@v.T in the paper,
    # which is mathematically an outer product (results in a matrix). But
    # in jax/numpy, if v is a 1D vector, v @ v.T would result in a scalar 
    # value instead. v is traditionally assumed to be a column vector. DO NOT
    # CONFUSE OUTER PRODUCT (v @ v.T) with dot product (v.T @ v). dot product
    # results in a scalar.
    return norm_squared * jnp.eye(len(v)) - jnp.outer(v, v) 

scaled_projection_func = jit(scaled_projection_func, backend='cpu')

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

@jit
def similarity_angle(a, b):
    dot = jnp.dot(a, b)
    norm_a = jnp.linalg.norm(a)
    norm_b = jnp.linalg.norm(b)
    cos_theta = dot / (norm_a * norm_b)
    return cos_theta

def signed_prox_func(x, clf, grad_h):
    """
    Calculates collinearity between f, G∇V(x, Q) and G(x)∇h(x)

    Args:
        x (jnp.array): State vector
        clf (functools.partial): clf function
        f (jnp.array): drift vector
        g (jnp.array): control matrix
        grad_h (float): value of ∇h(x)

    Returns:
        float: value (>=0) measures collinearity. Closer to 0 -> more collinear
    """

    grad_clf = grad(clf) # Gradient of original CLF wrt state
    grad_V = grad_clf(x) # gradient of extended CLF wrt state: see para below eq 23 in "Control Barrier Function-Based Quadratic  Programs Introduce Undesirable  Asymptotically Stable Equilibria"

    D = similarity_angle(grad_V, grad_h)

    return D

def signed_prox_func_grad_based(x, grad_V, grad_h):
    """
    Calculates collinearity between f, G∇V(x, Q) and G(x)∇h(x)

    Args:
        x (jnp.array): State vector
        clf (functools.partial): clf function
        f (jnp.array): drift vector
        g (jnp.array): control matrix
        grad_h (float): value of ∇h(x)

    Returns:
        float: value (>=0) measures collinearity. Closer to 0 -> more collinear
    """

    D = similarity_angle(grad_V, grad_h)

    return D




