"""Plot measured million-particle chunk timing and EQL step portability.

Reads the raw JSON files written by run_long_drift_step_density.py. Run after
the five CPU/CUDA chunk cases in the matching README section.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FILES = (
    "long-drift-1m-cpu-dop853-16-20260930.json",
    "long-drift-1m-cpu-dop853-16-chunk500k-20260930.json",
    "long-drift-1m-cuda-dop853-16-20260930.json",
    "long-drift-1m-cuda-dop853-16-chunk500k-20260930.json",
    "long-drift-1m-cuda-dop853-16-chunk1m-20260930.json",
)


def main() -> None:
    records = [json.loads((RESULTS / name).read_text(encoding="utf-8")) for name in FILES]
    if any(row["settings"]["particles"] != 1_000_000 for row in records):
        raise ValueError("the plot requires million-particle records")
    if any(row["settings"]["integrator"] != "dop853" or row["settings"]["steps_per_m"] != 16
           for row in records):
        raise ValueError("all records must use DOP853 at 16 steps/m")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    colors = {"cpu": "#145c8a", "cuda": "#b75228"}
    for device, label in (("cpu", "Ryzen 7 9800X3D · 61.6 GiB RAM"),
                          ("cuda", "RTX 5070 Ti · 15.9 GiB VRAM")):
        rows = sorted((row for row in records if row["settings"]["device"] == device),
                      key=lambda row: row["settings"]["chunk_size"])
        sizes = [row["settings"]["chunk_size"] for row in rows]
        times = [row["record"]["median_pair_seconds"] for row in rows]
        axes[0].plot(sizes, times, "o-", color=colors[device], linewidth=2,
                     markersize=7, label=label)
        for size, time in zip(sizes, times):
            axes[0].annotate(f"{time:.1f} s", (size, time), xytext=(0, 9),
                             textcoords="offset points", ha="center", fontsize=8)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xticks([32768, 49152, 500000, 1000000],
                       ["32,768", "49,152", "500,000", "1,000,000"])
    axes[0].tick_params(axis="x", labelrotation=25)
    axes[0].set_xlabel("Particles per chunk")
    axes[0].set_ylabel("Median time for 1 m + 10 m propagation (s)")
    axes[0].set_title("A  Million-particle throughput")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="center", bbox_to_anchor=(0.68, 0.68))

    report = records[0]["record"]["schedule"]
    short = report["eql_intervals_1m"]
    long = report["eql_intervals_10m"]
    if [(row["z_start"], row["z_stop"], row["steps"]) for row in short] != [
        (row["z_start"], row["z_stop"], row["steps"]) for row in long
    ]:
        raise ValueError("the EQL schedules differ between 1 m and 10 m")
    stations = [f"{row['z_start']:.2f}–{row['z_stop']:.2f} m" for row in short]
    x = np.arange(len(short))
    axes[1].bar(x - 0.18, [row["dz"] * 1000 for row in short], 0.36,
                color="#145c8a", label="1 m endpoint")
    axes[1].bar(x + 0.18, [row["dz"] * 1000 for row in long], 0.36,
                color="#b75228", label="10 m endpoint", hatch="//", alpha=0.85)
    axes[1].set_xticks(x, stations)
    axes[1].set_ylabel("Numerical EQL step size (mm)")
    axes[1].set_xlabel("Active field interval")
    axes[1].set_title("B  Longer exact drift leaves EQL resolution fixed")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, loc="upper right")

    fig.suptitle("30 kV TlF COMSOL-fit lens · DOP853 · 16 steps/m · float64",
                 fontweight="bold")
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"long-drift-step-density.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
