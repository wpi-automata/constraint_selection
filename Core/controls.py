import jax
import jax.numpy as jnp
from jax import grad

### CLFs ###
# @jax.jit
def vanilla_clf(state, goal):
    return jnp.linalg.norm(state - goal) ** 2

# @jax.jit
def vanilla_clf_dubins(state, goal):
    px, py, v, th = state
    gx, gy = goal

    dx = px - gx
    dy = py - gy

    V = 0.5 * (dx * dx + dy * dy) #+ v**2

    return V

def vanilla_clf_mult_dubins(state, goal):
    px, py, v, th = state
    gx, gy = goal

    dx = px - gx
    dy = py - gy

    V = 0.5 * (dx * dx + dy * dy) + v**2

    return V

def vanilla_clf_second_order(x, clf_func, dynamics, clf_gain, k1, k0):
    V = clf_func(x)
    grad_V = grad(clf_func, argnums=0)
    grad_V_x = grad_V(x)

    L_f_V = lambda x: jnp.reshape(grad_V(x) @ dynamics.f(x), ())
    Lf_2_V = grad(L_f_V)(x) @ dynamics.f(x)
    Lg_Lf_V = grad(L_f_V)(x) @ dynamics.g(x)

    coeff = clf_gain*jnp.array([k1, k0])

    rhs_V = -coeff@jnp.array([L_f_V(x), V]) - Lf_2_V 

    return V, Lg_Lf_V, rhs_V, grad_V_x

### CBFs ###
# @jax.jit
def vanilla_cbf_circle(x, obstacle, safe_radius):
    return jnp.linalg.norm(x[:2] - obstacle[:2]) ** 2 - safe_radius ** 2

def vanilla_cbf_second_order(x, cbf_func, obstacle, cbf_gain, dynamics):
    """
    Given a High-Order BCBF linear inequality constraint of relative
    degree 2: 

        h_ddot >= [alpha1 alpha2].T [h_dot h]

            where:
                h_dot = LfH
                h: position-based Belief Control Barrier Function constraint

    This function calculates everything in the result QP inequality except u:

        -LgLfh * u <= -[alpha1 alpha2].T [Lfh h] + Lf^2h
    """    
    h = cbf_func(x, obstacle)
    grad_h = grad(cbf_func, argnums=0) # ∇h(x)

    L_f_h = lambda x: jnp.reshape(grad_h(x, obstacle) @ dynamics.f(x), ())

    Lf_2_h = grad(L_f_h)(x) @ dynamics.f(x)
    Lg_Lf_h = grad(L_f_h)(x) @ dynamics.g(x)
    
    roots = jnp.array([-0.75]) # Manually select root to be in left half plane
    coeff = cbf_gain*jnp.poly(roots)
    
    rhs = coeff@jnp.array([L_f_h(x), h]) + Lf_2_h

    return h, Lg_Lf_h, rhs, grad_h(x, obstacle)
    

