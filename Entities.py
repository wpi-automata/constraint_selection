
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
    
    def eval_func(self, pos, func):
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
        x = pos

        val = func(x)
        grad = jax.grad(func)(x)

        L_f = jnp.dot(grad, self.dynamics.f(x))
        L_g = jnp.dot(grad, self.dynamics.g(x))

        return val, grad, L_f, L_g

class Agent(Entity):
    id: int
    clf_list: list[int] # List of CLFs assigned to this agent
    clf_completion_list: list[bool] # Flags to indicate whether CLF has been completed or not
    current_clf: int
    V: float
    L_f_V: jnp.ndarray
    L_g_V: jnp.ndarray
    cos_sim: float
    goal_switches: list[int]
    cbf_list: list[float]
    logs: list[str]
    
    def __init__(self, id, dt, init_pos, dynamics, U_MAX, clf_list,
                 min_dwell_time_threshold, similarity_angle_threshold, goal_completion_threshold):
        
        super().__init__(init_pos, dynamics, U_MAX)
        
        self.id = id
        self.current_clf = None
        self.V = None
        self.L_f_V = None
        self.L_g_V = None   
        self.cos_sim = None
        self.clf_list = clf_list
        self.clf_completion_list = [False] * len(clf_list)
        self.cbf_list = []
        self.clf_data_list = []
        self.logs = []
        self.goal_switches = {}
        self.lowest_CLF_value = jnp.inf
        self.lowest_CLF = None
        self.lowest_CLF_pos = None
        self.grad_V = None
        self.min_dwell_time_threshold = min_dwell_time_threshold
        self.similarity_angle_threshold = similarity_angle_threshold
        self.goal_completion_threshold = goal_completion_threshold
        self.last_switch_time = -min_dwell_time_threshold # To be able to initialize and switch at T = 0
        self.dt = dt
        self.initialized = False

    def __repr__(self):

        return "\n".join([
            f"Agent {self.id}",
            f"Current CLF: {self.current_clf}",
            f"V: {self.V}",
            f"L_f_V: {self.L_f_V}",
            f"L_g_V: {self.L_g_V}",
            f"cos_sim: {self.cos_sim}",
            f"clf_list: {self.clf_list}",
            f"clf_completion_list: {self.clf_completion_list}"
        ])

    def update_current_clf(self, conflict_data, k):
        ### 1. Update clf_completion_list
        for item in conflict_data:
            if self.clf_completion_list[item["clf_id"]] == False:
                goal = jnp.array(self.clf_list[item["clf_id"]].keywords["goal"])
                if self.euclidean_distance(goal) <= self.goal_completion_threshold:
                    self.clf_completion_list[item["clf_id"]] = True
                    self.logs.append(f"[Completion] Agent {self.id} reached goal {item['clf_id'] + 1} at k = {k:.3f} and x = {jnp.round(self.pos, 3)}")
    
        ### 2. Filter "complete" candidates 
        candidate_CLFs = [
            item for item in conflict_data
            if not self.clf_completion_list[item["clf_id"]]
        ]

        if not candidate_CLFs:
            return # All goals completed, nothing to change
        
        ### 3. Select lowest-conflict CLF
        sorted_candidate_CLFs = [c for c in candidate_CLFs if float(c["D"]) <= 1 - self.similarity_angle_threshold]

        best = None

        ### 4. Set values based on selected candidate: 
        if not len(sorted_candidate_CLFs) == 0: # No candidate CLF found, probably only 1 goal left that is conflicted
            best = min(sorted_candidate_CLFs, key=lambda c: float(c["D"]))

        # Switch if current option is not the best
        if best is not None and self.current_clf != best["clf_id"]:
            if k*self.dt - self.last_switch_time >= self.min_dwell_time_threshold:
                self.current_clf = best["clf_id"]
                self.logs.append(f"[Switch] Agent {self.id} switched to goal {best['clf_id'] + 1} at k = {k:.3f} and x = {jnp.round(self.pos, 3)}")
                self.goal_switches[k] = self.current_clf + 1

                self.V = best["V"]
                self.L_f_V = best["L_f_V"]
                self.L_g_V = best["L_g_V"]
                self.grad_V = best["grad_V"]
                self.cos_sim = float(best["D"])
                self.last_switch_time = k*self.dt

                if not self.initialized:
                    self.initialized = True
                    self.logs.append(f"Agent {self.id} initialized")
        else: # Just update current clf data
            self.V = self.clf_data_list[self.current_clf]["V"]
            self.L_f_V = self.clf_data_list[self.current_clf]["L_f_V"]
            self.L_g_V = self.clf_data_list[self.current_clf]["L_g_V"]
            self.grad_V = self.clf_data_list[self.current_clf]["grad_V"] 
            # self.cos_sim # FIGURE OUT HOW TO UPDATE THIS!

        if self.V < self.lowest_CLF_value:
            self.lowest_CLF_value = self.V 
            self.lowest_CLF = self.current_clf
            self.lowest_CLF_pos = self.pos

    def euclidean_distance(self, goal):
        return jnp.linalg.norm(self.pos - goal)
            
    def get_cbf_list_arrays(self):

        n = len(self.cbf_list)

        h_stack = None
        L_f_h_stack = None
        L_g_h_stack = None
        
        if n == 0:
            return h_stack, L_f_h_stack, L_g_h_stack
        
        L_f_h_shape = self.cbf_list[0]['L_f_h'].shape
        L_g_h_shape = self.cbf_list[0]['L_g_h'].shape

        h_stack = jnp.empty((n,))
        L_f_h_stack = jnp.empty((n,) + L_f_h_shape)
        L_g_h_stack = jnp.empty((n,) + L_g_h_shape)
        
        for i, cbf_data in enumerate(self.cbf_list):
            h_stack = h_stack.at[i].set(cbf_data['h'])
            L_f_h_stack = L_f_h_stack.at[i].set(cbf_data['L_f_h'])
            L_g_h_stack = L_g_h_stack.at[i].set(cbf_data['L_g_h'])
        
        return h_stack, L_f_h_stack, L_g_h_stack

class Obstacle(Entity):
    pass
    