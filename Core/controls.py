import jax
import jax.numpy as jnp
from jax import random, grad
from jax.scipy.stats import norm
from functools import partial
from jax.scipy.special import erf, erfinv

@jax.jit
def sinusoidal_trajectory(t, A=1.0, omega=1.0, v=1.0, phase=0.0):
    """
    Generate a 2D sinusoidal trajectory.

    Parameters:
        t (array): Time vector
        state (array): State vector
        A (float): Amplitude of sine wave
        omega (float): Angular frequency of sine wave
        v (float): Constant forward velocity in x-direction
        phase (float): Phase shift of sine wave

    Returns:
        x (ndarray): x-positions (linear)
        y (ndarray): y-positions (sinusoidal)
    """
    # t = jnp.asarray(t)
    # x = v * t
    # y = A * jnp.sin(omega * t + phase)
    # return jnp.array([x, y])
    t = jnp.asarray(t)
    T = t[-1]
    
    # define scalar functions of time
    def x_of_t(tt):
        return v * tt

    def y_of_t(tt):
        amp_ramp = jnp.sin(0.5 * jnp.pi * tt / T)
        return (A * amp_ramp) * jnp.sin(omega * tt + phase)

    # vectorize values and time-derivatives
    x = jax.vmap(x_of_t)(t)
    y = jax.vmap(y_of_t)(t)
    x_dot = jax.vmap(jax.grad(x_of_t))(t)
    y_dot = jax.vmap(jax.grad(y_of_t))(t)

    theta = jnp.arctan2(y_dot, x_dot)
    return jnp.stack([x, y, theta], axis=0)

@jax.jit
def s_trajectory(T, A=1.0, omega=0.5, v=1.0):
    """
    Generates an S-shaped sinusoidal trajectory starting from (0,0).

    Args:
        T (jnp.ndarray): time indices, shape (N,)
        A (float): amplitude of sinusoid
        omega (float): frequency parameter
        v (float): forward velocity scale

    Returns:
        traj: jnp.ndarray of shape (3, N) containing x, y, theta
    """
    # nominal path
    x = v * T
    y = A * jnp.sin(omega * T) + A

    # shift to start at (0,0)
    x = x - x[0]
    y = y - y[0]

    # first derivatives
    dx = v * jnp.ones_like(T)                 # <-- FIX: positive
    dy = A * omega * jnp.cos(omega * T)

    # heading
    theta = jnp.arctan2(dy, dx)
    return jnp.stack([x, y, theta], axis=0)


@jax.jit
def straight_trajectory(T, y_val=0.0, lin_v=1.0):
    """
    Generates a straight trajectory along x-axis with constant y.

    Args:
        T (jnp.ndarray): time indices, shape (N,)
        y_val (float): constant y value
        lin_v (float): linear velocity in x direction

    Returns:
        x, y, theta: each shape (N,)
    """
    x = lin_v * T
    y = jnp.ones_like(T) * y_val
    theta = jnp.zeros_like(T)
    return jnp.stack([x, y, theta], axis=0)

@jax.jit
def gain_schedule_ctrl(v_r, x, x_d, lambda1=1.0, kv=1.0, a1=1.0, a2=1.0):
    """
    Gain-scheduled controller (acceleration form).

    State x = [x, y, v, theta]
    Desired state x_d = [x_d, y_d, v_d, theta_d]

    Control output u = [a, omega]
      a     = longitudinal acceleration
      omega = yaw rate input
    """

    # Errors
    e_x = x[0] - x_d[0]
    e_y = x[1] - x_d[1]
    e_v = x[2] - v_r  # velocity error
    e_theta = x[3] - x_d[3]

    # Error vector
    e = jnp.array([e_x, e_v, e_y, e_theta])

    # Gains (scheduled)
    kx = lambda1
    ky = (a1) / (v_r)
    ktheta = (a2)

    # Gain matrix maps e -> [a, omega]
    K = jnp.array([
        [kx, kv, 0.0, 0.0],        # longitudinal channel
        [0.0, 0.0, ky, ktheta]     # lateral/heading channel
    ])

    # Nominal input (zero for straight-line ref)
    u_d = jnp.array([0.0, 0.0])

    # Control law
    u = u_d - K @ e

    return u

def update_trajectory_index(system_pos, traj, index, eta):
    """
    Advance trajectory index if system is within eta of current target point.
    
    Inputs:
        system_pos (jnp.ndarray): shape (3,)
        traj (jnp.ndarray): shape (N, 2)
        index (int): current index
        eta (float): threshold distance

    Returns:
        new_index (int): updated index (may be unchanged)
    """
    current_target = traj[index]
    dist = jnp.linalg.norm(system_pos - current_target)
    return jnp.where(dist < eta, jnp.minimum(index + 1, traj.shape[0] - 1), index)

# CLF: V(x) = ||x - goal||^2
def vanilla_clf(state, goal):
    return jnp.linalg.norm(state - goal) ** 2

def vanilla_clf_dubins_2D(state, goal):

    x = state[0]
    y = state[1]
    theta = state[3]

    x_d = goal[0]
    y_d = goal[1]

    theta_d = jnp.atan2(y_d - y, x_d - x)

    theta_err = theta - theta_d

    alpha = 1.0
    beta = 1.0
    gamma = 1.0

    V = alpha*(x - x_d)**2 + beta*(y - y_d)**2 # + gamma*theta_err**2

    return V

def vanilla_clf_x(state, goal):
    return ((state[0] - goal[0])**2).squeeze()

# @jax.jit
def vanilla_clf_dubins(state, goal):
    state = jnp.asarray(state).reshape(-1)  # ensure 1-D
    goal  = jnp.asarray(goal).reshape(-1)

    y, v, theta = state[1], state[2], state[3]

    x_dot = v * jnp.cos(theta)
    y_dot = v * jnp.sin(theta)

    y_d = goal[1]
    e_y = (y_d - y) - y_dot

    lyap = 0.5 * e_y**2
    Kv = 0.5

    num = Kv * lyap + (y * y_dot)**2 + y_dot**2
    den = 1e-6 + (y * x_dot)**2

    return num / den

def clf_1D_doubleint(state, goal):
    """
    Returns lyapunov function for driving system to goal. This lyapunov function
    ensures LgV is not zero. Therefore, it can be used with a double integrator
    1D system. The (x - x_d)*\dot{x} term ensures that the value of this 
    function is zero at x = x_d. Both terms are squared to make sure that the
    function is positive definite. The \dot{x} term is responsible for ensuring
    that LgV is not zero.
 
    Args:
        state (numpy.ndarray): State vector [x x_dot].T
        goal (numpy.ndarray): 1D goal (desired x value)
    """
    x = state[0]
    x_dot = state[1]

    diff = x - goal

    #  GAMMA: Controls settling time. 
    # LAMBDA: VERY SENSITIVE! Increasing this value helps reach goal faster. I think it also controls oscillations. This value should be low, around 0.5 - 1.0.
    #     MU: Helps in convergence to goal when system is near it. Near the goal, the "diff" (see below) might be close to zero. So this
              # relies on velocity to help the system reach the goal. 

    GAMMA = 2.4
    LAMBDA = 1.0
    MU = 1.0 
    lyap = (GAMMA*diff + LAMBDA*x_dot)**2 + MU*x_dot**2

    return lyap[0]
 

# CBF: h(x) = ||x - obstacle||^2 - safe_radius^2
def vanilla_cbf_circle(x, obstacle, safe_radius):
    return jnp.linalg.norm(x[:2] - obstacle) ** 2 - safe_radius ** 2

def dubins_goal_clf_analytical_terms(x, clf_func, goal, dynamics, clf_gain):
    """
    Analytical CLF terms for Dubins/unicycle goal navigation with state:
      x = [px, py, v, theta]
    Control:
      u = omega (heading rate), affects theta_dot

    Uses CLF:
      V = 0.5 * ||p - p_goal||^2

    Returns:
      V:      scalar
      LgLfV:  scalar (coefficient multiplying omega in V_ddot)
      rhs:    scalar RHS for constraint:  LgLfV * omega <= rhs   (add +delta in QP if relaxing)

    Derivation (with v = x[2]):
      dx = px - gx, dy = py - gy
      Vdot  = v * s
      Vddot = v^2 + v * q * omega
      s = dx*cos(theta) + dy*sin(theta)
      q = -dx*sin(theta) + dy*cos(theta)

    Then with second-order CLF inequality:
      Vddot <= -k1 * Vdot - k0 * V (+ delta)
    =>  (v*q) * omega <= -k1*(v*s) - k0*V - v^2
    """
    px, py, v, th = x
    gx, gy = goal

    dx = px - gx
    dy = py - gy

    # CLF
    V = 0.5 * (dx * dx + dy * dy)

    # body-frame components of position error
    c = jnp.cos(th)
    s = jnp.sin(th)

    s_g = dx * c + dy * s                  # forward component
    q_g = -dx * s + dy * c                 # lateral component

    Vdot = v * s_g

    # For Dubins with constant v, vdot = 0
    # Vddot = v^2 + v*q_g*omega
    LgLfV = v * q_g                         # coefficient on omega
    Lf2V = v * v                            # drift part in Vddot

    # Choose stable 2nd-order gains (critically damped default)
    k1 = 2.0
    k0 = 1.0

    rhs = -k1 * Vdot - k0 * V - Lf2V

    LgLfV = jnp.atleast_1d(LgLfV)
    rhs   = jnp.atleast_1d(rhs)

    return V, LgLfV, rhs, jnp.array([
        px - gx,
        py - gy,
        0.0,
        0.0,
    ])


def vanilla_clf_second_order(x, clf_func, goal, dynamics, clf_gain):
    V = clf_func(x, goal)
    grad_V = grad(clf_func, argnums=0)
    grad_V_x = grad_V(x, goal)

    L_f_V = lambda x: jnp.reshape(grad_V(x, goal) @ dynamics.f(x), ())
    Lf_2_V = grad(L_f_V)(x) @ dynamics.f(x)
    Lg_Lf_V = grad(L_f_V)(x) @ dynamics.g(x)

    roots = jnp.array([-0.75]) # Manually select root to be in left half plane
    coeff = clf_gain*jnp.poly(roots)

    # rhs of # LgLfV u <= -[omega_1 omega_2].T @[V_dot V] - Lf^2V
    rhs_V = -coeff@jnp.array([L_f_V(x), V]) - Lf_2_V 

    return V, Lg_Lf_V, rhs_V, grad_V_x

def vanilla_cbf_circle_higher_order(x, obstacle, safe_radius, cbf_gain, dynamics):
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
    h = vanilla_cbf_circle(x, obstacle, safe_radius)
    grad_h = grad(vanilla_cbf_circle, argnums=0) # ∇h(x)

    L_f_h = lambda x: jnp.reshape(grad_h(x, obstacle, safe_radius) @ dynamics.f(x), ())

    Lf_2_h = grad(L_f_h)(x) @ dynamics.f(x)
    Lg_Lf_h = grad(L_f_h)(x) @ dynamics.g(x)
    
    roots = jnp.array([-0.75]) # Manually select root to be in left half plane
    coeff = cbf_gain*jnp.poly(roots)
    
    rhs = coeff@jnp.array([L_f_h(x), h]) + Lf_2_h

    return h, Lg_Lf_h, rhs, grad_h(x, obstacle, safe_radius)

def vanilla_cbf_wall(state, obstacle):
    return obstacle[0] - state[0]

    

