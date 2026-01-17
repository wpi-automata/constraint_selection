import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

def load_no_cbf_compare_csv(path):
    """
    Loads a CSV like:

    ,Run #,No Switch No CBF,No Switch,ssd_init_poses,ssd_goals,Diff,,,,
    ,0,172,187,0.41,1.22,15,,,,
    ...

    Returns:
      headers: list[str] (keeps only the meaningful columns)
      data:    np.ndarray shape (N, D) floats (NaN where missing)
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

    # Parse subsequent rows that look like data (Run # is numeric)
    data_rows = []
    for row in rows[header_idx + 1 :]:
        if not row or all(c.strip() == "" for c in row):
            continue

        # Align row length
        if len(row) < len(raw_header):
            row = row + [""] * (len(raw_header) - len(row))

        # Extract kept columns
        kept = [row[j].strip() for j in keep_cols]

        # Must have a numeric Run # in the first kept column
        try:
            float(kept[0])
        except Exception:
            continue

        # Convert to float; blanks -> NaN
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
    csv_path = "time_delay_comp_150.csv" # "no_cbf_compare.csv"  # <-- change if needed
    headers, data = load_no_cbf_compare_csv(csv_path)

    # Column indices
    col_idx = {h: i for i, h in enumerate(headers)}
    run_col = col_idx["Run #"]

    # Columns to plot (exclude Run #)
    plot_cols = [i for i, h in enumerate(headers) if h != "Run #"]

    # Enforce NaN-free rows for specific columns (these are the ones you care about)
    required = ["No Switch No CBF", "No Switch", "ssd_init_poses", "ssd_goals", "Diff"]
    req_cols = [col_idx[c] for c in required]
    mask = ~np.isnan(data[:, req_cols]).any(axis=1)
    data = data[mask]

    # Extract named arrays
    diff = data[:, col_idx["Diff"]]
    ssd_init = data[:, col_idx["ssd_init_poses"]]
    ssd_goals = data[:, col_idx["ssd_goals"]]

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
        
        # Quartiles
        q25, q50, q75 = np.percentile(x, [25, 50, 75])
        # plt.axvline(q25, linestyle="--", label="Q1")
        ax.axvline(q50, linestyle="-",  label="Median", color="black")
        # plt.axvline(q75, linestyle="--", label="Q3")
        ax.axvspan(q25, q75, alpha=0.2, label="IQR", color="red", zorder=3)

        counts, bin_edges, _ = plt.hist(x, bins=15, color="grey", edgecolor="black")
        ax.set_xticks(bin_edges)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}"))

        ax.set_title(headers[j])
        ax.legend()

    plt.suptitle("Histograms of Metrics (excluding Run #)")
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

    counts, bin_edges, _ = ax.hist(
        x, bins=25, color="grey", edgecolor="black"
    )

    ax.set_xticks(bin_edges)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))

    ax.set_title("Diff [CBF - No CBF]")
    ax.legend()

    plt.tight_layout()


    # -------------------------------
    # 2) Box plots (Figure 2, 3 subplots)
    # -------------------------------
    plt.figure(figsize=(10, 4))

    # (1) No Switch No CBF vs No Switch
    plt.subplot(1, 3, 1)
    plt.boxplot(
        [
            data[:, col_idx["No Switch No CBF"]],
            data[:, col_idx["No Switch"]],
        ],
        labels=["No Switch No CBF", "No Switch"],
        showfliers=True,
    )
    plt.title("Completion Iterations")

    # (2) SSD init poses vs SSD goals
    plt.subplot(1, 3, 2)
    plt.boxplot(
        [
            data[:, col_idx["ssd_init_poses"]],
            data[:, col_idx["ssd_goals"]],
        ],
        labels=["ssd_init_poses", "ssd_goals"],
        showfliers=True,
    )
    plt.title("Spatial Dispersion (SDD)")

    # (3) Diff only
    plt.subplot(1, 3, 3)
    plt.boxplot(
        data[:, col_idx["Diff"]],
        labels=["Diff"],
        showfliers=True,
    )
    plt.title("Diff: No Switching (CBF − No CBF)")

    plt.suptitle("Box Plots by Metric Group")
    plt.tight_layout()

    # --------------------------
    # 4) Scatter: Diff vs ssd_goals
    # -------------------------------
    plt.figure(figsize=(8, 4))

    # Diff vs ssd_init_poses
    plt.subplot(1, 2, 1)
    plt.scatter(ssd_init, diff, s=20)
    plt.axhline(0)
    plt.xlabel("SDD (init poses)")
    plt.ylabel("Diff")
    plt.title("Diff vs SDD (Init Poses)")

    # Diff vs ssd_goals
    plt.subplot(1, 2, 2)
    plt.scatter(ssd_goals, diff, s=20)
    plt.axhline(0)
    plt.xlabel("SDD (goals)")
    plt.ylabel("Diff")
    plt.title("Diff vs SSD (Goals)")

    plt.tight_layout()

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_trisurf(
        ssd_init,
        ssd_goals,
        diff,
        cmap="coolwarm",
        linewidth=0.2,
    )

    ax.set_xlabel("SSD (init poses)")
    ax.set_ylabel("SSD (goals)")
    ax.set_zlabel("Diff")
    ax.set_title("Diff surface over SSD space")

    fig.colorbar(surf, ax=ax, shrink=0.6, label="Diff")

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
