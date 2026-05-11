from IPython.display import display
from spot.jupyter import display_inline
import spot
spot.setup()

def get_automaton():
    pairs = ['A', 'B']

    actions = [f"p{x}" for x in pairs] + [f"d{x}" for x in pairs]

    complete_all_dropoffs = "(" + " & ".join(f"F d{x}" for x in pairs) + ")"
    pickup_before_dropoff = " & ".join(f"(!d{x} U p{x})" for x in pairs)


    # complete_all_dropoffs = "F(" + " & ".join(f"d{x}" for x in pairs) + ")"
    # pickup_before_dropoff     = " & ".join(f"(!p{x} R !d{x})" for x in pairs)

    no_simultaneous_next_flip = " & ".join(
    f"G(!((!{a} & X{a}) & (!{b} & X{b})))"
    for i, a in enumerate(actions)
    for b in actions[i+1:])

    no_simultaneous_flip = " & ".join(
    f"G(!({a} & {b}))"
    for i, a in enumerate(actions)
    for b in actions[i+1:])

    formula_str = f"({complete_all_dropoffs}) & ({pickup_before_dropoff}) & ({no_simultaneous_flip})"

    print(formula_str)

    aut = spot.translate(formula_str, 'parity', 'deterministic')

    print(aut.to_str())
    print(aut.is_deterministic()) 
    dot = aut.to_str('dot')
    with open("aut.dot", "w") as f:
        f.write(dot) # visualize using: dot -Tpng -Gdpi=300 aut.dot -o aut.png

    bdict = aut.get_dict()

    init_state = aut.get_init_state_number()
    accepting = [s for s in range(aut.num_states()) if aut.state_is_accepting(s)]

    transitions = []

    for s in range(aut.num_states()):
        for t in aut.out(s):
            cond_str = spot.bdd_format_formula(bdict, t.cond)

            transitions.append({
                "src": s,
                "dst": t.dst,
                "cond": cond_str
            })

    return aut, init_state, accepting, bdict, transitions, actions

def find_valid_action_state_pairs(aut, bdict, q, actions):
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

    for transition in aut.out(q): 
        cond_str = spot.bdd_format_formula(bdict, transition.cond)
        
        for action in actions:
            if f"{action}" in cond_str and not (f"!{action}" in cond_str):
                valid_action_state_pairs.append((action, transition.dst))

    return valid_action_state_pairs

# def allowed_actions(aut, bdict, q, actions):
#     """
#     Check which actions are allowed according to current automata.

#     Args:
#         aut (_type_): Automata
#         bdict (_type_): BDD Dictionary
#         q (_type_): Current Automata State

#     Returns:
#         list[(a, qn)]: List of all allowed (action, state) pairs from current state
#     """
#     ok = []

#     for a in actions:
#         qn = step_aut(aut, bdict, q, actions)

#         if qn is not None:
#             ok.append((a, qn))

#     return ok

def dist(a, b):
    return ((a[0] - b[0])**2 + (a[1] - b[1])**2) ** 0.5

def choose_action_progress(q, robot_pos, locs, aut, bdict, actions):
    """
    Decices next goal (pickup/dropoff) location by evaluating current
    automaton state and robot position.

    Args:
        q (_type_): Current automaton state
        robot_pos (_type_): Current robot position (proxy for TS)
        locs (dict(string, (float, float))): Pickup/dropoff locations

    Returns:
        (str, int): actiona label, q
    """

    candidates = find_valid_action_state_pairs(aut, bdict, q, actions)

    best = None
    best_cost = float('inf')

    for (a, q_next) in candidates:
        cost = dist(robot_pos, locs[a])

        if cost < best_cost:
            best_cost = cost
            best = (a, q_next)

    return best

def main():

    locs = {
        "pA": (1, 1),
        "dA": (5, 5),
        "pB": (8, 1),
        "dB": (10, 5),
    }

    robot_positions = [
        (0, 0),
        (1, 1),
        (5, 5),
    ]

    aut, init_state, accepting, bdict, transitions, actions = get_automaton()

    num_states = aut.num_states() # always numbered [0, n-1]
    accepting_states = {s for s in range(num_states) if aut.state_is_accepting(s)} # usually "0" is accepting
    non_accepting_states = [s for s in range(num_states) if s not in accepting]

    # Simulation automaton transitions
    for i in non_accepting_states: # The final state is zero by default
        

        q = i
        candidates = find_valid_action_state_pairs(aut, bdict, q, actions)
        print(f"q{i} -> ", candidates)

        # robot_pos = robot_positions[i]
        # action, q_next = choose_action_progress(q, robot_pos, locs, aut, bdict, actions)
        # print(f"\nStep {i}")
        # print("Robot:", robot_pos)
        # print("Action chosen:", action)
        # print("Old q:", q)
        # print("New q:", q_next)

        # q = q_next

if __name__ == "__main__":
    main()


