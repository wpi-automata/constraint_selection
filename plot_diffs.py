import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def load_no_cbf_compare_csv(path):
    """
    Loads a CSV like:

    ,Run #,No Switch No CBF,No Switch,sdd_init_poses,sdd_goals,Diff,,,,
    ,0,172,187,0.41,1.22,15,,,,
    ...

    Returns:
      headers: list[str] (keeps only the meaningful columns)
      data:    np.ndarray shape (N, D) floats (NaN where missing)

    NOTE:
      - First meaningful column is assumed to be runs.
      - This loader does NOT rely on specific header names besides finding the header row.
    """
    with open(path, "r", newline="") as f:
        rows = list(csv.reader(f))

    # Find header row (the one containing "Run #")
    header_idx = None
    for r_i, row in enumerate(rows):
        if any(cell.strip() == "Run #" for cell in row):
            header_idx = r_i
            break
    if header_idx is None:
        raise ValueError('Could not find a header row containing "Run #".')

    raw_header = [c.strip() for c in rows[header_idx]]

    # Keep only meaningful header columns (non-empty)
    keep_cols = [j for j, h in enumerate(raw_header) if h != ""]
    headers = [raw_header[j] for j in keep_cols]

    # Parse subsequent rows that look like data (Run # is numeric in first kept column)
    data_rows = []
    for row in rows[header_idx + 1 :]:
        if not row or all(c.strip() == "" for c in row):
            continue

        # Align row length
        if len(row) < len(raw_header):
            row = row + [""] * (len(raw_header) - len(row))

        # Extract kept columns
        kept = [row[j].strip() for j in keep_cols]

        # Must have a numeric run index in the first kept column
        try:
            float(kept[0])
        except Exception:
            continue

        # Convert to float; blanks/non-numeric -> NaN
        vals = []
        for x in kept:
            if x == "":
                vals.append(np.nan)
            else:
                try:
                    vals.append(float(x))
                except Exception:
                    vals.append(np.nan)

        data_rows.append(vals)

    if not data_rows:
        raise ValueError("No data rows parsed from CSV.")

    data = np.array(data_rows, dtype=float)
    return headers, data


def main():
    csv_path = "time_delay_comp_150.csv"
    headers, data = load_no_cbf_compare_csv(csv_path)

    if data.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns (run + col2 + col3). Got {data.shape[1]}.")

    # Positional assumptions (NO hardcoded names)
    run_col = 0
    col2 = 1
    col3 = 2

    headers[-1] = f"Diff [{headers[col3]} - {headers[col2]}]"

    # Columns to plot (exclude runs)
    plot_cols = list(range(1, data.shape[1]))

    # Rows must be NaN-free for col2 and col3 (the ones you care about)
    req_cols = [col2, col3]
    mask = ~np.isnan(data[:, req_cols]).any(axis=1)
    data = data[mask]

    # Named arrays
    x2 = data[:, col2]  # "col2"
    x3 = data[:, col3]  # "col3"

    # -------------------------------
    # 1) Histograms (Figure 1)
    # -------------------------------
    num = len(plot_cols)
    ncols = 3
    nrows = int(np.ceil(num / ncols))
    plt.figure(figsize=(5 * ncols, 3 * nrows))

    for k, j in enumerate(plot_cols, start=1):
        ax = plt.subplot(nrows, ncols, k)
        x = data[:, j]

        q25, q50, q75 = np.percentile(x, [25, 50, 75])
        ax.axvline(q50, linestyle="-", label="Median", color="black")
        ax.axvspan(q25, q75, alpha=0.2, label="IQR", color="red", zorder=3)

        counts, bin_edges, _ = ax.hist(x, bins=15, color="grey", edgecolor="black")
        ax.set_xticks(bin_edges)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))

        # Prefer actual header, fallback to Column j
        title = headers[j] if j < len(headers) and headers[j].strip() else f"Column {j}"
        ax.set_title(title)
        ax.legend()

    plt.suptitle("Histograms of Metrics")
    plt.tight_layout()

    # -------------------------------
    # 2) Last histogram ONLY (Figure 2)
    # -------------------------------
    j = plot_cols[-1]
    x = data[:, j]

    plt.figure(figsize=(6, 4))
    ax = plt.gca()

    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    ax.axvline(q50, linestyle="-", color="black", label="Median")
    ax.axvspan(q25, q75, alpha=0.2, color="red", label="IQR", zorder=3)

    counts, bin_edges, _ = ax.hist(x, bins=25, color="grey", edgecolor="black")
    ax.set_xticks(bin_edges)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))

    last_title = headers[j] if j < len(headers) and headers[j].strip() else f"Column {j}"
    ax.set_title(last_title)
    ax.legend()

    plt.tight_layout()

    # -------------------------------
    # 3) Box plots (Figure 3, 3 subplots)
    # -------------------------------
    plt.figure(figsize=(10, 4))

    # (1) col2 vs col3
    plt.subplot(1, 3, 1)
    plt.boxplot([x2, x3], tick_labels=[headers[col2], headers[col3]], showfliers=True)
    plt.title(f"Completion Iterations")

    # (2) "SDD" pair if available: use columns 3 and 4 if they exist
    # Rename in plot text as SDD (Standard Distance Deviation)
    plt.subplot(1, 3, 2)
    if data.shape[1] >= 5:
        sdd_init = data[:, 3]
        sdd_goals = data[:, 4]
        plt.boxplot([sdd_init, sdd_goals], tick_labels=["sdd_init_poses", "sdd_goals"], showfliers=True)
        plt.title("Spatial Dispersion (SDD)")
    else:
        plt.text(0.5, 0.5, "No SDD columns (need >= 5 cols)", ha="center", va="center")
        plt.axis("off")

    # (3) Diff if available: use column 5 if it exists, otherwise last column
    plt.subplot(1, 3, 3)
    diff_col = 5 if data.shape[1] > 5 else plot_cols[-1]
    diff = data[:, diff_col]
    plt.boxplot(diff, tick_labels=[headers[-1]], showfliers=True)
    plt.title(headers[-1])

    plt.suptitle("Box Plots by Metric Group")
    plt.tight_layout()

    # --------------------------
    # 5) Scatter + 3D surface using SDD and Diff (if available)
    # -------------------------------
    if data.shape[1] >= 6:
        sdd_init = data[:, 3]
        sdd_goals = data[:, 4]
        diff = data[:, 5]

        # Ensure finite rows for these plots
        mask2 = ~np.isnan(np.c_[sdd_init, sdd_goals, diff]).any(axis=1)
        sdd_init = sdd_init[mask2]
        sdd_goals = sdd_goals[mask2]
        diff = diff[mask2]

        plt.figure(figsize=(8, 4))

        plt.subplot(1, 2, 1)
        plt.scatter(sdd_init, diff, s=20)
        plt.axhline(0)
        plt.xlabel("SDD (init poses)")
        plt.ylabel(headers[-1])
        plt.title(f"{headers[-1]} vs SDD (Init Poses)")

        plt.subplot(1, 2, 2)
        plt.scatter(sdd_goals, diff, s=20)
        plt.axhline(0)
        plt.xlabel("SDD (goals)")
        plt.ylabel(headers[-1])
        plt.title(f"{headers[-1]} vs SDD (Goals)")

        plt.tight_layout()

        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection="3d")

        surf = ax.plot_trisurf(
            sdd_init,
            sdd_goals,
            diff,
            cmap="coolwarm",
            linewidth=0.2,
        )

        ax.set_xlabel("SDD (init poses)")
        ax.set_ylabel("SDD (goals)")
        ax.set_zlabel("Diff")
        ax.set_title(f"{headers[-1]} surface over SDD space")

        fig.colorbar(surf, ax=ax, shrink=0.6, label="Diff", location="left")
        plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
