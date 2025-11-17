import os

def extract_completion_times(parent_dir, cases):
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


if __name__ == "__main__":
    parent = "/home/rwalia/Projects/automata_lab/constraint_selection/Results/batch_1"  # ← change this
    cases = ["no_switch", "switch", "cos_sim"]
    # cases = ["switch", "cos_sim"]
    data = extract_completion_times(parent, cases)

    print("\n=== Completion Times ===")
    for case, runs in data.items():
        print(f"\nCase: {case}")
        for run_id, t in runs.items():
            print(f"  {run_id}: {t}")
