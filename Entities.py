
import jax.numpy as jnp
from Dynamics import *

class Entity:
    pos: jnp.ndarray
    dynamics: ControlAffineDynamics
    U_MAX: jnp.ndarray

    def __init__(self, init_pos, dynamics, U_MAX):
        self.dynamics = dynamics
        self.pos = init_pos
        self.U_MAX = U_MAX

    def x_dot(self, u):
        return self.dynamics.x_dot(self.pos, u)
    
    def eval_func(self, func, *args):
        """
        Evaluate value, gradient and Lie derivatives for a given
        function (scalar) "func" with respect to the system dynamics.

        Args:
            func (_type_): _description_

        Returns:
            val: Value of the function
            grad: Gradient of function wrt entity system dynamics
            L_f, L_g: Lie derivatives
        """
        x = self.pos

        val = func(x, *args)
        grad = jax.grad(func)(x, *args)

        L_f = jnp.dot(grad, self.dynamics.f(x))
        L_g = jnp.dot(grad, self.dynamics.g(x)  )

        return val, grad, L_f, L_g

class Agent(Entity):
    def grads(func):
        func

    pass
    
class Obstacle(Entity):
    pass