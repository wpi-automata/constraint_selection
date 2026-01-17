import os
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

import os
import re
import csv

def analyze_conflicts(parent_dir, cases):

    """
    Finds highest and lowest distance-based conflicts. 


    Returns:
        dictionary: Dictionary with conflicts stored as follows:

                    results = 

                    {'case_0': {'run_0': xx.xxx, 'run_1': xx.xxx, ..... 'run_N': xx.xxx},
                     'case_1': {'run_0': xx.xxx, 'run_1': xx.xxx, ..... 'run_N': xx.xxx},
                     .
                     .
                     .
                     'case_N': {'run_0': xx.xxx, 'run_1': xx.xxx, ..... 'run_N': xx.xxx}
                     }
                    
    """

    # Regex that matches either a single float or array([ ... ])
    conflict_pattern = re.compile(
        r"'conflict'\s*:\s*(?:array\(\s*\[([^\]]+)\]\s*\)|([0-9.+-eE]+))"
    )
    # group(1) → contents inside array([ ... ])
    # group(2) → single float match

    results = {c: {} for c in cases}

    for case in cases:
        case_path = os.path.join(parent_dir, case)

        if not os.path.isdir(case_path):
            print(f"Warning: Case directory missing: {case_path}")
            continue

        for run_name in sorted(os.listdir(case_path)):
            run_path = os.path.join(case_path, run_name)
            param_path = os.path.join(run_path, "sim_params.txt")

            if not os.path.isfile(param_path):
                continue

            try:
                with open(param_path, "r") as f:
                    text = f.read()
            except Exception as e:
                print(f"Error reading {param_path}: {e}")
                continue

            match = conflict_pattern.search(text)
            if not match:
                continue

            if match.group(1):    # array([...]) case
                vals = [float(v) for v in match.group(1).split(",")]
                conflict_val = min(vals)   # choose lowest from array
            else:
                conflict_val = float(match.group(2))  # single value

            results[case][run_name] = conflict_val

    # Print summary
    print("\n=== Conflict summary per case ===")
    for case in cases:
        case_data = results[case]

        if not case_data:
            print(f"{case}: No valid conflict values found.")
            continue

        # Only completed / parsed runs
        valid_runs = {k: v for k, v in case_data.items() if v is not None}

        if not valid_runs:
            print(f"{case}: No valid conflict values found.")
            continue

        # find min and max
        min_run = min(valid_runs, key=valid_runs.get)
        max_run = max(valid_runs, key=valid_runs.get)

        print(f"\nCase: {case}")
        print(f"  Lowest conflict : {valid_runs[min_run]:.4f}  (run {min_run})")
        print(f"  Highest conflict: {valid_runs[max_run]:.4f}  (run {max_run})")

    return results

def longest_shortest_runs(results):
    """
    Returns longest and shortest runs for all cases.
    
    Args:
        results (dictionary): Dictionary containing longest/shortest runs for each cases, formatted as:

                    results = 

                    {'case_0': {'longest': xx.xxx, 'shortest': xx.xxx},
                     'case_1': {'longest': xx.xxx, 'shortest': xx.xxx},
                     .
                     .
                     .
                     'case_N': {'longest': xx.xxx, 'shortest': xx.xxx}
                     }
    """

    results = {c: {} for c in cases}

    for case, runs in results.items():
        # Filter out None values
        valid = [(run, t) for run, t in runs.items() if t is not None]
        invalid = [run for run, t in runs.items() if t is None]

        print(f"\n=== {case} ===")

        if not valid:
            print("No completed runs.")
            continue

        print(f"Completed: {(len(valid)/len(runs))*100}%")
        print(f"  Incomplete runs: {invalid}")

        # Sort by time
        valid_sorted = sorted(valid, key=lambda x: x[1])

        # Shortest
        shortest_run, shortest_time = valid_sorted[0]

        results[case]["shortest"] = {shortest_run, shortest_time}

        # Longest
        longest_run, longest_time = valid_sorted[-1]

        results[case]["longest"] = {longest_run, longest_time}

        print(f"Shortest time: {shortest_time:.4f}  (run {shortest_run})")
        print(f"Longest time : {longest_time:.4f}  (run {longest_run})")

    return results

def get_valid_runs(results):
    """
    Keep only runs where ALL cases have a non-None completion time.
    Return a dict-of-dicts in the SAME FORMAT as `results`.
    """

    cases = list(results.keys())

    # Get intersection of run names
    all_runs = None
    for case in cases:
        run_names = set(results[case].keys())
        all_runs = run_names if all_runs is None else all_runs & run_names

    # Filter to only runs where ALL cases have valid times
    valid_runs = []
    for run in all_runs:
        if all(results[case].get(run) is not None for case in cases):
            valid_runs.append(run)

    # ---- Build aligned_results in same structure as `results` ----
    valid_results = {case: {} for case in cases}

    for case in cases:
        for run in valid_runs:
            valid_results[case][run] = results[case][run]

    return valid_results


def plot_completion_times(results):
    """
    results: dict returned by extract_completion_times()
        { case_name : { run_id : completion_time_or_None } }
    """

    # Convert results → lists of valid completion times
    case_names = list(results.keys())
    clean_data = []

    for case in case_names:
        times = [
            t for t in results[case].values()
            if (t is not None)
        ]
        clean_data.append(times)

    # Make the plot
    plt.figure(figsize=(8, 5))

    box = plt.boxplot(clean_data,
                      labels=case_names,
                      patch_artist=True,
                      showfliers=True)  # show outliers as dots

    # Optional: give each box a color
    colors = ["#FF9999", "#99CCFF", "#C2FF99"]  # pastel red, blue, green
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)

    plt.ylabel("Completion Time")
    plt.title("Completion Time Distribution Across Cases")
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

def extract_completion_times(parent_dir, cases):
    """
    Parses the batch results. Results are expected to be stored as follows: 

        parent_dir
        ├── case_name
            ├── run#
                ├── gradients_D.png
                ├── sim_log.txt
                ├── sim_params.txt
                └── trajectory_metrics.png

    Complete time (if present) is stored as the last line in sim_log.txt:

        "Completion time: xx.xxx"
    
    If absent, the run did not complete in the set iteration limit.

    Args:
        parent_dir (string): Root dir where results are stored
        cases (list(string)): list of case_name values

    Returns:
        dictionary: Completion times are stored as follows: 

                results = 

                    {'case_0': {'run_0': xx.xxx, 'run_1': xx.xxx, ..... 'run_N': xx.xxx},
                     'case_1': {'run_0': xx.xxx, 'run_1': xx.xxx, ..... 'run_N': xx.xxx},
                     .
                     .
                     .
                     'case_N': {'run_0': xx.xxx, 'run_1': xx.xxx, ..... 'run_N': xx.xxx}
                     }
    """
    results = {c: {} for c in cases}

    for case in cases:
        case_path = os.path.join(parent_dir, case)

        if not os.path.isdir(case_path):
            print(f"Warning: Case directory not found: {case_path}")
            continue

        for run_name in sorted(os.listdir(case_path)):
            run_path = os.path.join(case_path, run_name)
            log_path = os.path.join(run_path, "sim_log.txt")

            # Skip if no log file
            if not os.path.isfile(log_path):
                results[case][run_name] = None
                continue

            # Read last line safely
            try:
                with open(log_path, "r") as f:
                    lines = f.read().strip().splitlines()
            except Exception as e:
                print(f"Error reading: {log_path}: {e}")
                results[case][run_name] = None
                continue

            if not lines:
                results[case][run_name] = None
                continue

            last_line = lines[-1].strip()

            # Check format: "Completion time: float_value"
            if last_line.startswith("Completion time:"):
                try:
                    value = float(last_line.split(":")[1].strip())
                    results[case][run_name] = value
                except ValueError:
                    results[case][run_name] = None
            else:
                # experiment did not complete
                results[case][run_name] = None

    return results

def print_sim_completion_iters(base_folder, case_name, max_i):
    """
    Looks for:
    base_folder/case_name/i/sim_log.txt
    and extracts the completion iteration k.
    """
    pattern = re.compile(r"\[Sim Completion\]\s+at k\s*=\s*([\d\.]+)")

    for i in range(max_i):
        log_path = os.path.join(base_folder, case_name, str(i), "sim_log.txt")

        if not os.path.isfile(log_path):
            print(f"[{i}] sim_log.txt not found")
            continue

        with open(log_path, "r") as f:
            content = f.read()

        match = pattern.search(content)
        if match:
            k = match.group(1)
            print(f"{k}")
        else:
            print(f"[{i}] Sim completion not found")

def _parse_array_list_block(block_text: str):
    """
    Given text like:
      [array([0.195, 0.861]), array([0.411, 0.18 ])]
    return: [np.array([..]), np.array([..]), ...]
    """
    # Grab contents inside each array([ ... ])
    inner = re.findall(r"array\(\s*\[\s*([^\]]+?)\s*\]\s*\)", block_text, flags=re.DOTALL)
    out = []
    for s in inner:
        # Extract floats (handles spaces, newlines, - signs, scientific notation)
        nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", s)
        out.append(np.array([float(v) for v in nums], dtype=float))
    return out

def read_init_poses_and_goals(base_folder, case_name, max_i, filename="sim_params.txt", verbose=False):
    """
    Looks for:
      base_folder/case_name/i/sim_params.txt
    Extracts init_poses and goals (lists of numpy arrays).
    Returns dict: {i: {"init_poses": [...], "goals": [...]}} for successful parses.
    """
    results = {}

    for i in range(max_i):
        path = os.path.join(base_folder, case_name, str(i), filename)
        if not os.path.isfile(path):
            if verbose:
                print(f"[{i}] {filename} not found")
            continue

        with open(path, "r") as f:
            content = f.read()

        # Extract the bracketed list for each key (non-greedy)
        m_init = re.search(r"'init_poses'\s*:\s*(\[[\s\S]*?\])\s*,\s*'goals'\s*:", content)
        m_goals = re.search(r"'goals'\s*:\s*(\[[\s\S]*?\])\s*,\s*'goal_assignments'\s*:", content)

        if not m_init or not m_goals:
            if verbose:
                print(f"[{i}] Could not find init_poses/goals blocks")
            continue

        init_block = m_init.group(1)
        goals_block = m_goals.group(1)

        init_poses = _parse_array_list_block(init_block)
        goals = _parse_array_list_block(goals_block)

        if verbose:
            print(f"[{i}] init_poses: {len(init_poses)} arrays, goals: {len(goals)} arrays")

        results[i] = {"init_poses": init_poses, "goals": goals}

    return results

def standard_distance_deviation(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=float)
    c = points.mean(axis=0)
    sq_dists = np.sum((points - c)**2, axis=1)
    return float(np.sqrt(np.mean(sq_dists)))

def save_sdd_csv(data: dict, csv_path: str):
    """
    data: {run_idx: {"init_poses": [...], "goals": [...]}}

    CSV columns:
    run_idx, sdd_init_poses, sdd_goals
    """
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_idx", "sdd_init_poses", "sdd_goals"])

        for run_idx in sorted(data.keys()):
            init_pts = np.array(data[run_idx]["init_poses"])
            goal_pts = np.array(data[run_idx]["goals"])

            sdd_init = standard_distance_deviation(init_pts)
            sdd_goals = standard_distance_deviation(goal_pts)

            writer.writerow([run_idx, sdd_init, sdd_goals])

if __name__ == "__main__":
    # parent = str(Path.home() / "Projects/constraint_selection/Results/batch")
    parent = str(Path.cwd() / "Results" / "batch" / "more_agents_more_goals")
    # cases = ["no_switch", "barrier", "cos_sim", "mixed"]
    
    # time_results = extract_completion_times(parent, cases)
    # distance_conflict_results = analyze_conflicts(parent, cases)
    # longest_shortest_results = longest_shortest_runs(time_results)
    # aligned_time_results = get_valid_runs(time_results)

    # plot_completion_times(aligned_time_results)

    sub_case = "15_a_10_g"

    cases = [f"no_switch_{sub_case}", f"cos_sim_best_{sub_case}"]#, "cos_sim_best", "cos_sim_mean"]

    for case in cases:
        print(case)
        max_i = 100
        print_sim_completion_iters(parent, case, max_i)
    
        data = read_init_poses_and_goals(parent, case, max_i)
        save_sdd_csv(data, f"CSVs/{sub_case}_sdd.csv")

        # Example: get run 7
        # run7_init = data[7]["init_poses"]
        # run7_goals = data[7]["goals"]
