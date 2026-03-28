import jax
import jax.numpy as jnp
from jax import grad

### CLFs ###
@jax.jit
def vanilla_clf(state, goal):
    return jnp.linalg.norm(state[:2] - goal[:2] + 1e-6) ** 2
@jax.jit
def vanilla_clf_dubins(state, goal):
    px, py, v, th = state
    gx, gy = goal

    dx = px - gx
    dy = py - gy

    V = 0.5 * (dx * dx + dy * dy) #+ v**2

    return V

@jax.jit
def braun_clf_controller(state, goal):
    # See:
    # Robot Navigation Through Cluttered Environments: A Lyapunov Based Control Design Approach (Extended Version)
    # Lyapunov based dynamic controller designs for reach-and-avoid problems
    #NOTE: THIS FUNCTION IS INCOMPLETE. NEED TO ADD EXPRESSIONS FOR ACC AND Q (See equations below fig 5 in first reference): THIS NEEDS EXTENDED DUBINS MODEL (THAT TRACKS OMEGA AS WELL)
    """
    Compute control inputs u1 (acceleration) and u2 (angular rate)
    for unicycle state [p1, p2, v, theta].

    Parameters
    ----------
    state : array-like (4,)
        State [p1, p2, v, theta]
    goal : array-like (2,)
        Desired position [p1_goal, p2_goal]

    Returns
    -------
    u1, u2 : float
        Control inputs
    """

    def v_field(p_bar):
        p1, p2 = p_bar

        v1 = 20*p1*p2**2 + 25*p1**3 + 20*p2**3
        v2 = 20*p1*p2

        return jnp.array([v1, v2])

    p1, p2, v, theta = state
    p = jnp.array([p1, p2])
    goal = jnp.array(goal)

    # Rotation matrix
    R = jnp.array([
        [jnp.cos(theta), -jnp.sin(theta)],
        [jnp.sin(theta),  jnp.cos(theta)]
    ])

    # Position error in body frame
    p_bar = R.T @ (goal - p)
    p_bar_1, p_bar_2 = p_bar

    v_des = v_field(p_bar)

    # Control laws (simplified form)
    u1 = -v + v_des[0] + (75*p_bar_1**2 + 20*p_bar_2**2)*(-v + theta*p_bar_2) - (60*p_bar_2**2 + 40*p_bar_1*p_bar_2) * theta*p_bar_1
    u2 = -theta + v_des[1] + 20*p_bar_2*(-v + theta*p_bar_2) - 20*p_bar_1**2*theta

    # a = -v + u1 + (75*p_bar_1**2 + 20*p_bar_2**2)*(-v + )

    return jnp.array([u1, u2])

@jax.jit
def unicycle_proportional_controller(state, goal, v_d=None):
    # adopted from: https://github.com/bardhh/cbfkit/blob/main/src/cbfkit/systems/unicycle/models/accel_unicycle/controllers/proportional_controller.py

    _, _, v, theta = state
    goal = jnp.array(goal)

    Kp_pos = 1.0
    Kp_theta = 0.5

    error_pos = jnp.subtract(goal[:2], state[:2])
    theta_d = jnp.arctan2(error_pos[1], error_pos[0])

    # Calculate distance to goal
    dist = jnp.linalg.norm(error_pos)

    # Calculate robust heading error in [-pi, pi]
    theta_error = theta_d - theta
    theta_error = (theta_error + jnp.pi) % (2 * jnp.pi) - jnp.pi

    # Desired velocity
    if v_d is None:
        v_d = Kp_pos * dist
    v_d = jnp.minimum(2.0, v_d)

    # Acceleration control
    accel = Kp_pos * (v_d - v)

    # Angular velocity control
    omega = Kp_theta * theta_error

    return jnp.array([accel, omega])

@jax.jit
def braun_unicycle_clf(state, goal):
    # Only valid where control inputs are v, theta_dot (NOT acc and theta_dot)

    p1, p2, v, theta = state
    p = jnp.array([p1, p2])
    goal = jnp.array(goal)

    P1 = jnp.array([[1, 1], [1, 2]])
    P2 = jnp.array([[1, 0], [0, 0]])
    P3 = jnp.array([[0, 0], [0, 1]])

    R = jnp.array([
        [jnp.cos(theta), -jnp.sin(theta)],
        [jnp.sin(theta),  jnp.cos(theta)]
    ])

    z_diff = p - goal

    V_term_1 =  0.5*(z_diff.T @ R @ P1 @ R.T @ z_diff)
    V_term_2 = 0.25*(z_diff.T @ R @ P2 @ R.T @ z_diff)**4
    V_term_3 = 0.25*(z_diff.T @ R @ P3 @ R.T @ z_diff)**4

    V = V_term_1 + V_term_2 + V_term_3

    return V

def vanilla_clf_mult_dubins(state, goal):
    px, py, v, th = state
    gx, gy = goal

    dx = px - gx
    dy = py - gy

    V = 0.5 * (dx * dx + dy * dy) + v**2/(dx * dx + dy * dy)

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
@jax.jit
def vanilla_cbf_circle(x, obstacle, safe_radius):
    return jnp.linalg.norm(x[:2] - obstacle[:2] + 1e-6) ** 2 - safe_radius ** 2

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
    

