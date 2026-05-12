import spot
import string
import numpy as np

class DispatchAutomaton:
    def __init__(self, pickup_locs, dropoff_locs, goal_completion_threshold):
        """
        Creates an automaton that choses next location (pickup/dropoff).

        Args:
            pickup_locs  (np.ndarray[np.float64]):  List of pickup locations
            dropoff_locs (np.ndarray[np.float64]): List of dropoff locations
            goal_completion_threshold (float):   Proximity threshold for marking
                                                 a pickup/dropoff location as
                                                 completed
        """

        self.loc_labels = list(string.ascii_uppercase[:len(pickup_locs)])

        self.a = None

        self.locs = {}
        for i, x in enumerate(self.loc_labels):
            self.locs[f"p{x}"] = pickup_locs[i, :]
            self.locs[f"d{x}"] = dropoff_locs[i, :]
            
        self.goal_completion_threshold = goal_completion_threshold
        
        self.actions = [f"p{x}" for x in self.loc_labels] + [f"d{x}" for x in self.loc_labels]

        complete_all_dropoffs = "(" + " & ".join(f"F d{x}" for x in self.loc_labels) + ")"
        pickup_before_dropoff = " & ".join(f"(!d{x} U p{x})" for x in self.loc_labels)

        no_simultaneous_next_flip = " & ".join(
        f"G(!((!{a} & X{a}) & (!{b} & X{b})))"
        for i, a in enumerate(self.actions)
        for b in self.actions[i+1:])

        no_simultaneous_flip = " & ".join(
        f"G(!({a} & {b}))"
        for i, a in enumerate(self.actions)
        for b in self.actions[i+1:])

        formula_str = f"({complete_all_dropoffs}) & ({pickup_before_dropoff}) & ({no_simultaneous_flip})"

        # print(f"Formula: {formula_str}")

        self.aut = spot.translate(formula_str, 'parity', 'deterministic')

        # print(aut.to_str())
        dot = self.aut.to_str('dot')
        with open("aut.dot", "w") as f:
            f.write(dot) # visualize using: dot -Tpng -Gdpi=300 aut.dot -o aut.png

        self.init_state = self.aut.get_init_state_number()
        self.q = self.init_state

        self.accepting_states = [s for s in range(self.aut.num_states()) if self.aut.state_is_accepting(s)]

        print(f"Init State: {self.init_state} | Accepting States: {self.accepting_states}")

    def find_valid_action_state_pairs(self):
        """
        Find all valid actions and the corresponding "next states" they lead up to
        from this state.'
        Args:
            aut (_type_): _description_
            bdict (_type_): _description_
            q (_type_): _description_
            true_props (_type_): _description_

        Returns:
            _type_: _description_
        """

        valid_action_state_pairs = []
        bdict = self.aut.get_dict()

        for transition in self.aut.out(self.q): 
            cond_str = spot.bdd_format_formula(bdict, transition.cond)
            
            for action in self.actions:
                if f"{action}" in cond_str and not (f"!{action}" in cond_str):
                    valid_action_state_pairs.append((action, transition.dst))

        return valid_action_state_pairs

    def dist(self, a, b):
        return ((a[0] - b[0])**2 + (a[1] - b[1])**2) ** 0.5

    def next_best_action_state(self, robot_pos):
        """
        Decices next goal (pickup/dropoff) location by evaluating current
        automaton state and robot position.

        NOTE: THIS FUNCTION ASSUMES THAT THE ONLY ACTIONS THAT WILL PROGRESS THE 
            THE AUTOMATON TO THE NEXT STATE ARE WITHOUT NEGATION (i.e. pA, and dA
            instead of !pA and !dA).

        Args:
            q (_type_): Current automaton state
            robot_pos (_type_): Current robot position (proxy for TS)
            locs (dict(string, (float, float))): Pickup/dropoff locations

        Returns:
            (str, int): actiona label, q
        """

        candidates = self.find_valid_action_state_pairs()
        # print(f"{q} -> ", candidates)

        best = (None, None)
        best_cost = float('inf')

        for (a, q_next) in candidates:
            cost = self.dist(robot_pos, self.locs[a])

            if cost < best_cost:
                best_cost = cost
                best = (a, q_next)

        return best
    
    def step(self, robot_pos):
        self.a, q_next = self.next_best_action_state(robot_pos)

        # Transition in automaton
        if self.dist(self.locs[self.a], robot_pos) <= self.goal_completion_threshold:
            print(f"({self.q}, {self.a}) -> {q_next}")
            self.q = q_next

    def get_current_action_goal(self):
        return self.locs[self.a]

# Sample code to simulate stepping through automaton
def main():

    locs = [(-10, 1), (8, 1), (5, 5), (10, 5)] # pA, pB, dA, dB

    pickup_locs = np.array([[-10, 1], [8, 1]], dtype=np.float64)
    dropoff_locs = np.array([[5, 5], [10, 5]], dtype=np.float64)

    # locs = {
    #     "pA": (-10, 1),
    #     "dA": (5, 5),
    #     "pB": (8, 1),
    #     "dB": (10, 5),
    # }

    dispatcher = DispatchAutomaton(pickup_locs, dropoff_locs, goal_completion_threshold=0.5)

    robot_pos = (0, 0)

    i = 0

    '''
    Hardcoded for sanity check - matches pB -> dB -> pA -> dA (the order in
    which the automaton steps with current "locs" and "robot_pos = (0, 0)")
    '''
    robot_positions = [(8, 1), (10, 5), (-10, 1), (5, 5)]

    q_last = dispatcher.q
    dispatcher.step(robot_pos)

    # Simulation automaton transitions
    while dispatcher.q not in dispatcher.accepting_states: # The final state is zero by default
        robot_pos = robot_positions[i]
        dispatcher.step(robot_pos)

        if q_last != dispatcher.q:
            i = i + 1

if __name__ == "__main__":
    main()


