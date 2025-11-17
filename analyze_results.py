import os
import matplotlib.pyplot as plt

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
    parent = "/home/rwalia/Projects/automata_lab/constraint_selection/Results/batch"  # ← change this
    cases = ["no_switch", "switch", "cos_sim"]
    # cases = ["switch", "cos_sim"]
    results = extract_completion_times(parent, cases)

    print("\n=== Completion Times ===")
    for case, runs in results.items():
        print(f"\nCase: {case}")
        for run_id, t in runs.items():
            print(f"  {run_id}: {t}")

    plot_completion_times(results)
