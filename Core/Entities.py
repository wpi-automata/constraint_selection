
import jax.numpy as jnp
from Core.Dynamics import *
import functools

def _eval_clf(dynamics, pos, func, clf_gain):
    x = pos

    V = func(x)
    grad = jax.grad(func)(x)

    L_f_V = jnp.dot(grad, dynamics.f(x))
    L_g_V = jnp.dot(grad, dynamics.g(x))

    u_coeff_V = L_g_V
    rhs_V = -L_f_V - clf_gain * V

    return V, grad, u_coeff_V, rhs_V

_eval_clf_cpu = jax.jit(
    _eval_clf,
    backend="cpu",
    static_argnums=(0, 2, 3),  # dynamics, clf_func and clf_gain are static
)

def _get_cbf_arrays(cbf_dict, dynamics):
    
    n = len(cbf_dict)

    h_stack = None
    rhs_h_stack = None
    u_coeff_h_stack = None
    
    if n == 0:
        return h_stack, rhs_h_stack, u_coeff_h_stack
    
    L_f_h_shape = ()
    L_g_h_shape = (dynamics.g_matrix.shape[1], )

    h_stack = jnp.empty((n,))
    rhs_h_stack = jnp.empty((n,) + L_f_h_shape)
    u_coeff_h_stack = jnp.empty((n,) + L_g_h_shape)
    
    for i, data in enumerate(cbf_dict.values()):
        h_stack = h_stack.at[i].set(data['h'])
        rhs_h_stack = rhs_h_stack.at[i].set(data['rhs_h'])
        u_coeff_h_stack = u_coeff_h_stack.at[i].set(data['u_coeff_h'])
    
    return h_stack, rhs_h_stack, u_coeff_h_stack

get_cbf_arrays_cpu = jax.jit(
    _get_cbf_arrays,
    backend="cpu",
    static_argnums=(1)
)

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
    
    def eval_clf(self, pos, func, clf_gain):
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
        return _eval_clf_cpu(self.dynamics, pos, func, clf_gain)

class Agent(Entity):
    id: int
    goal_dict: dict[int, functools.partial] # List of CLFs assigned to this agent
    goal_completion_dict: dict[int, bool] # Flags to indicate whether CLF has been completed or not
    current_clf: int
    V: float
    rhs_V: jnp.ndarray
    u_coeff_V: jnp.ndarray
    cos_sim: float
    goal_switches: dict[int, int]
    cbf_dict: dict[int, dict]
    logs: list[str]
    
    def __init__(self, id, dt, init_pos, dynamics, U_MAX, goal_dict,
                 min_dwell_time_threshold, similarity_angle_threshold,
                 goal_completion_threshold, cbf_threshold, case):
        
        super().__init__(init_pos, dynamics, U_MAX)
        
        self.id = id
        self.dt = dt
        self.initialized = False

        self.current_clf = None                                         # ID of current CLF (which goal it corresponds to)
        self.V = None                                                   
        self.rhs_V = None
        self.u_coeff_V = None   
        self.grad_V = None                                              # current CLF grad Value
        self.cos_sim = None

        self.goal_dict = goal_dict                                      
        self.goal_completion_dict = {}
        for goal_id in self.goal_dict.keys():
            self.goal_completion_dict[goal_id] = False                   

        self.cbf_dict = []                                              # list[dict[str, jnp.ndarray | int]]
                                                                        #   dict keys:
                                                                        #       id: int
                                                                        #       h: jnp.ndarray (scalar)
                                                                        #       rhs_h: jnp.ndarray
                                                                        #       u_coeff_h: jnp.ndarray
                                                                        #       grad_h: jnp.ndarray 

        self.clf_data_list = []                                         # dict[dict[str, jnp.ndarray | int]]
                                                                        #   dict keys:
                                                                        #       'id': int,
                                                                        #       'V': jnp.ndarray,        # scalar
                                                                        #       'rhs_V': jnp.ndarray,    # scalar
                                                                        #       'u_coeff_V': jnp.ndarray,    # vector
                                                                        #       'grad_V': jnp.ndarray    # vector
        self.logs = []                                                  # list[str] of information about initialization, goal switching and goal completion

        self.goal_switches = {}                                         # dict[simulation_iteration (int), clf_id (int)]                         
        self.lowest_CLF_value = jnp.inf                                 # [debug] lowest recorded CLF value
        self.lowest_CLF_id = None                                       # [debug] lowest recorded CLF id
        self.lowest_CLF_pos = None                                      # [debug] lowest recorded CLF position
        
        self.min_dwell_time_threshold = min_dwell_time_threshold        # float
        self.similarity_angle_threshold = similarity_angle_threshold    # float 
        self.goal_completion_threshold = goal_completion_threshold      # float
        self.cbf_threshold = cbf_threshold
        self.last_switch_time = -min_dwell_time_threshold               # To be able to initialize and switch at T = 0

        self.case = case
        self.completion_iter = jnp.inf
        self.last_goal_completion_iter = -jnp.inf
    def __repr__(self):

        return "\n".join([
            f"Agent {self.id}",
            f"Current CLF: {self.current_clf}",
            f"V: {self.V}",
            f"rhs_V: {self.rhs_V}",
            f"u_coeff_V: {self.u_coeff_V}",
            f"cos_sim: {self.cos_sim}",
            f"goal_dict: {self.goal_dict}",
            f"goal_completion_dict: {self.goal_completion_dict}"
        ])

    def update_current_clf(self, conflict_dict, k):
        # 1. Update goal_completion_dict
        for clf_id in conflict_dict.keys():
            if self.goal_completion_dict[clf_id] == False:
                goal = jnp.asarray(self.goal_dict[clf_id].keywords["goal"])
                if self.euclidean_distance(goal) <= self.goal_completion_threshold:
                    self.goal_completion_dict[clf_id] = True
                    self.logs.append(f"[Goal Completion] Agent {self.id} reached goal {clf_id} at k = {k:.3f} and x = {jnp.round(self.pos, 3)}")
                    self.last_goal_completion_iter = k
    
        # 2. Filter "complete" candidates 
        candidate_CLFs_dict = {}
        
        for clf_id, value in conflict_dict.items():
            if not self.goal_completion_dict[clf_id]:
                candidate_CLFs_dict[clf_id] = value

        if not candidate_CLFs_dict:
            if self.completion_iter == jnp.inf:
                self.completion_iter = k
                self.logs.append(f"[Completion] Agent {self.id} completed all goals at k = {k:.3f} and x = {jnp.round(self.pos, 3)}")
            return # All goals completed, nothing to change
        
        # 3. Set values based on selected candidates: 
        best_clf_id = None
        min_cos = None

        valid_CLFs = {}

        for clf_id, clf_data in candidate_CLFs_dict.items():
            cos_vals = list(clf_data["cos_sim_dict"].values())

            if len(cos_vals) > 0:
                if self.case == "cos_sim_best":
                    min_cos = min(cos_vals)

                    if min_cos <= (1 - self.similarity_angle_threshold): # If mininum cos_sim value in this list does not meet the requirement, then no cos_sim value will.
                        valid_CLFs[clf_id] = min_cos

                elif self.case == "cos_sim_mean":
                    min_cos = sum(cos_vals)/len(cos_vals)

                    if min_cos <= (1 - self.similarity_angle_threshold)/2.0:
                        valid_CLFs[clf_id] = min_cos

        if not len(valid_CLFs) == 0: # No candidate CLF found, probably only 1 goal left that is conflicted
            best_clf_id = min(valid_CLFs, key=valid_CLFs.get)
        else:
            best_clf_id = list(candidate_CLFs_dict.keys())[0]

        if self.case == "no_switch" and self.initialized: # switch only if initialized (otherwise self.current_clf will be None)
            # Don't switch goal if current is not complete
            if  not self.goal_completion_dict[self.current_clf]:
                best_clf_id = self.current_clf
            else:
                best_clf_id = list(candidate_CLFs_dict.keys())[0] # JUST PICK THE FIRST CLF: NOT SURE IF THIS IS THE CLOSEST CLF, OR THE FIRST CLF IN THE ORDER OF CLFs TO BE COMPLETED

        # Switch if current option is not the best
        if best_clf_id is not None and self.current_clf != best_clf_id:

            if not self.initialized:
                self.initialized = True

                self.current_clf = best_clf_id
                
                self.logs.append(f"Agent {self.id} initialized with goal {self.current_clf}")
                
                self.goal_switches[k] = self.current_clf
                self.V = candidate_CLFs_dict[best_clf_id]["V"]
                self.rhs_V = candidate_CLFs_dict[best_clf_id]["rhs_V"]
                self.u_coeff_V = candidate_CLFs_dict[best_clf_id]["u_coeff_V"]
                self.grad_V = candidate_CLFs_dict[best_clf_id]["grad_V"]
                self.cos_sim = min_cos
                self.last_switch_time = k*self.dt

            else:
                time_condition = k*self.dt - self.last_switch_time >= self.min_dwell_time_threshold

                if time_condition is True:

                    self.logs.append(f"[Switch] Agent {self.id} switched to goal {best_clf_id} at k = {k:.3f} and x = {jnp.round(self.pos, 3)}")
                    
                    self.current_clf = best_clf_id
                    self.goal_switches[k] = self.current_clf
                    self.V = candidate_CLFs_dict[best_clf_id]["V"]
                    self.rhs_V = candidate_CLFs_dict[best_clf_id]["rhs_V"]
                    self.u_coeff_V = candidate_CLFs_dict[best_clf_id]["u_coeff_V"]
                    self.grad_V = candidate_CLFs_dict[best_clf_id]["grad_V"]
                    self.cos_sim = min_cos
                    self.last_switch_time = k*self.dt

        else: # Just update current clf data
            self.V = candidate_CLFs_dict[self.current_clf]["V"]
            self.rhs_V = candidate_CLFs_dict[self.current_clf]["rhs_V"]
            self.u_coeff_V = candidate_CLFs_dict[self.current_clf]["u_coeff_V"]
            self.grad_V = candidate_CLFs_dict[self.current_clf]["grad_V"] 

        if self.V < self.lowest_CLF_value:
            self.lowest_CLF_value = self.V 
            self.lowest_CLF_id = self.current_clf
            self.lowest_CLF_pos = self.pos

    def euclidean_distance(self, goal):
        return jnp.linalg.norm(self.pos - goal)
            
    def get_cbf_arrays(self):

        return get_cbf_arrays_cpu(self.cbf_dict, self.dynamics)

class Obstacle(Entity):
    pass
    