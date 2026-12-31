"""Render the saved solver accuracy, throughput, and inverse-fit comparisons.

Example::

    python benchmarks/plot_solver_tradeoffs.py \
      --accuracy benchmarks/results/collision-location-accuracy-typical-interior_wall-10000-cpu-20260928.json \
      --throughput benchmarks/results/hard-throughput-1000000-cpu.json \
      --inverse benchmarks/results/laser-fit-convergence-cuda-20260928.json \
      --output-dir benchmarks/figures

Only supplied campaigns are plotted. Each output is saved as PNG and SVG;
``plot-manifest.json`` records the exact input-file hashes.

Use ``--production-tradeoff`` with both ``--accuracy`` and ``--throughput``
inputs to write a single figure pairing 10k-ray accuracy with the selected
production timing count (100k by default).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"rk4": "#2166ac", "dop853": "#b35806"}
STEP_MARKERS = {16: "o", 32: "s", 64: "^", 128: "D", 256: "P"}


def _read(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    return [(path, json.loads(path.read_text(encoding="utf-8"))) for path in paths]


def _hardware(records: list[tuple[Path, dict[str, Any]]]) -> str:
    for _, record in records:
        environment = record.get("environment", {})
        hardware = environment.get("hardware") or record.get("hardware_and_software") or {}
        if hardware:
            cpu = hardware.get("cpu_model") or hardware.get("processor") or "CPU unrecorded"
            threads = hardware.get("logical_cpu_count") or hardware.get("cpu_count_logical")
            ram = hardware.get("system_memory_bytes") or hardware.get("system_memory_total_bytes")
            devices = hardware.get("cuda_devices") or []
            gpu = devices[0].get("name", "GPU unrecorded") if devices else "GPU unrecorded"
            vram = devices[0].get("memory_bytes") or devices[0].get("total_memory_bytes") if devices else None
            items = [cpu]
            if threads:
                items.append(f"{threads} logical CPUs")
            if ram:
                items.append(f"{ram / 2**30:.1f} GiB RAM reported")
            items.append(gpu)
            if vram:
                items.append(f"{vram / 2**30:.1f} GiB VRAM")
            return "  |  ".join(items)

        # The inverse-fit runner has a compact environment schema instead of
        # hardware_and_software. Use its device and host-memory fields when it
        # is plotted by itself.
        device = environment.get("device")
        device_name = environment.get("device_name")
        if device_name or environment.get("host_total_ram_bytes"):
            items = [device_name or ("CUDA device" if device == "cuda" else "CPU unrecorded")]
            memory = environment.get("device_memory_bytes")
            if memory:
                label = "VRAM" if device == "cuda" else "device RAM"
                items.append(f"{memory / 2**30:.1f} GiB {label}")
            host_ram = environment.get("host_total_ram_bytes")
            if host_ram:
                items.append(f"{host_ram / 2**30:.1f} GiB host RAM")
            threads = environment.get("cpu_count_logical")
            if threads:
                items.append(f"{threads} logical CPUs")
            return "  |  ".join(items)
    return "Hardware details are in the source JSON records"


def _dtype_label(records: list[tuple[Path, dict[str, Any]]]) -> str:
    dtypes = set()
    for _, record in records:
        dtype = record.get("configuration", {}).get("dtype") or record.get("settings", {}).get("dtype")
        if dtype:
            dtypes.add(str(dtype))
    if not dtypes:
        return "precision unrecorded"
    return next(iter(dtypes)) if len(dtypes) == 1 else "mixed precision"


def _footer(fig: Any, label: str, records: list[tuple[Path, dict[str, Any]]]) -> None:
    software = None
    for _, record in records:
        environment = record.get("environment", {})
        hardware = environment.get("hardware") or record.get("hardware_and_software", {})
        torch_version = environment.get("torch") or hardware.get("torch")
        if torch_version:
            driver = hardware.get("nvidia_driver_version")
            if not driver and hardware.get("cuda_devices"):
                driver = hardware["cuda_devices"][0].get("driver_version")
            software = f"PyTorch {torch_version}  |  NVIDIA driver {driver or 'unrecorded'}"
            break
    fig.text(0.5, 0.028, f"{_hardware(records)}  |  {_dtype_label(records)}",
             ha="center", va="bottom", fontsize=8, color="#444444")
    fig.text(0.5, 0.011, f"{software or 'Software versions in source JSON'}  |  {label}",
             ha="center", va="bottom", fontsize=7, color="#555555")


def _save(fig: Any, base: Path) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs = [base.with_suffix(".png"), base.with_suffix(".svg")]
    fig.savefig(outputs[0], dpi=180, bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    svg_text = outputs[1].read_text(encoding="utf-8")
    outputs[1].write_text(
        "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
        encoding="utf-8",
    )
    plt.close(fig)
    return outputs


def _merge_manifest_history(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Keep prior inputs and outputs while refreshing hashes for live inputs."""
    if not manifest_path.exists():
        return manifest

    previous = json.loads(manifest_path.read_text(encoding="utf-8"))

    input_items: dict[str, dict[str, Any]] = {}
    for item in previous.get("inputs", []):
        if not isinstance(item, dict) or "path" not in item:
            continue
        path = str(item["path"])
        saved = dict(item)
        source = Path(path)
        if source.is_file():
            saved["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        input_items[path] = saved
    for item in manifest.get("inputs", []):
        if isinstance(item, dict) and "path" in item:
            input_items[str(item["path"])] = item
    manifest["inputs"] = list(input_items.values())

    output_items = list(dict.fromkeys(previous.get("outputs", [])))
    for item in manifest.get("outputs", []):
        if item not in output_items:
            output_items.append(item)
    manifest["outputs"] = output_items
    return manifest


def _accuracy_rows(records: list[tuple[Path, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for _, record in records:
        if "source_runs" not in record:
            continue
        settings = record["settings"]
        finest = max(settings["reference_steps"])
        device = record["environment"]["device"]
        for source_name, block in record["source_runs"].items():
            for run in block["runs"]:
                comparison = run["comparison"]
                if comparison["reference_steps"] != finest:
                    continue
                rows.append({
                    "device": device,
                    "source": source_name,
                    "particles": settings["particles"],
                    "integrator": run["integrator"],
                    "steps": run["steps"],
                    "seconds": comparison["forward_median_seconds"],
                    "p99_m": comparison["interior_side_wall_position_error_m"].get("p99"),
                    "max_m": comparison["interior_side_wall_position_error_m"].get("max"),
                    "hit_mismatches": comparison["collision_id_symmetric_difference_count"],
                    "trace_l2": comparison["detector_trace"].get("relative_l2_error"),
                    "total_count_difference": comparison["detector_trace"].get("signed_total_count_difference"),
                })
    return rows


def plot_accuracy(records: list[tuple[Path, dict[str, Any]]], output_dir: Path) -> list[Path]:
    rows = _accuracy_rows(records)
    if not rows:
        return []
    devices = [device for device in ("cpu", "cuda") if any(row["device"] == device for row in rows)]
    fig, axes = plt.subplots(2, len(devices), figsize=(7 * len(devices), 9), squeeze=False)
    for column, device in enumerate(devices):
        contacts = [row for row in rows if row["device"] == device and row["source"] == "interior_wall"]
        # The aperture-matched typical source supersedes earlier no-aperture diagnostics.
        typical = [row for row in rows if row["device"] == device and row["source"] == "typical"]
        ax_contact, ax_trace = axes[0, column], axes[1, column]
        for row in contacts:
            if row["max_m"] is None:
                continue
            color = COLORS[row["integrator"]]
            x, maximum = row["seconds"], max(row["max_m"] * 1e6, 1e-4)
            p99 = max((row["p99_m"] or 0) * 1e6, 1e-4)
            ax_contact.plot([x, x], [p99, maximum], color=color, alpha=0.55, lw=1.5)
            marker = "x" if row["hit_mismatches"] else "o"
            ax_contact.scatter(x, maximum, color=color, marker=marker, s=55, zorder=3)
            ax_contact.annotate(str(row["steps"]), (x, maximum), xytext=(5, 4),
                                textcoords="offset points", fontsize=8)
        ax_contact.axhline(25, color="#666666", ls="--", lw=1, label="25 µm guide")
        ax_contact.set_yscale("log")
        ax_contact.set_ylabel("Maximum interior contact error (µm)")
        ax_contact.set_xlabel("10k-ray forward time (s; one run)")
        ax_contact.set_title(f"{device.upper()}: interior wall contacts")
        ax_contact.grid(alpha=0.2, which="both")
        for row in typical:
            if row["trace_l2"] is None:
                continue
            color = COLORS[row["integrator"]]
            x, y = row["seconds"], 100 * row["trace_l2"]
            ax_trace.scatter(x, y, color=color, s=55)
            ax_trace.annotate(str(row["steps"]), (x, y), xytext=(5, 4),
                              textcoords="offset points", fontsize=8)
        ax_trace.set_ylabel("Hard laser-trace relative L2 error (%)")
        ax_trace.set_xlabel("10k-ray forward time (s; one run)")
        ax_trace.set_title(f"{device.upper()}: typical beam with entrance aperture")
        ax_trace.grid(alpha=0.2)
    handles = [plt.Line2D([], [], color=color, marker="o", ls="", label=name.upper())
               for name, color in COLORS.items()]
    handles.append(plt.Line2D([], [], color="black", marker="x", ls="", label="collision IDs differ"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=3)
    fig.suptitle("Solver accuracy versus small-batch time", y=1.01, fontsize=15)
    fig.subplots_adjust(hspace=0.4, wspace=0.3, bottom=0.09, top=0.91)
    _footer(fig, "Labels are step counts; contact segment spans p99 to maximum", records)
    return _save(fig, output_dir / "accuracy_tradeoff")


def plot_throughput(records: list[tuple[Path, dict[str, Any]]], output_dir: Path) -> list[Path]:
    by_count: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for _, record in records:
        if record.get("benchmark") != "Chunked production hard-propagation throughput":
            continue
        for row in record["runs"]:
            by_count[row["total_particles"]].append(row)
    outputs = []
    for count, rows in sorted(by_count.items()):
        single_chunk_per_panel = all(
            len({row["chunk_size"] for row in rows
                 if row["source_mode"] == source and row["device"] == device}) <= 1
            for source in ("typical", "near_wall") for device in ("cpu", "cuda")
        )
        fig, axes = plt.subplots(2, 2, figsize=(13, 9),
                                 sharex=not single_chunk_per_panel, sharey="row")
        for row_index, source in enumerate(("typical", "near_wall")):
            for column, device in enumerate(("cpu", "cuda")):
                ax = axes[row_index, column]
                selected = [row for row in rows if row["source_mode"] == source and row["device"] == device]
                if single_chunk_per_panel:
                    selected.sort(key=lambda row: (row["integrator"], row["steps"]))
                    for index, row in enumerate(selected):
                        ax.bar(index, row["particles_per_second"] / 1e6,
                               color=COLORS[row["integrator"]], alpha=0.8)
                    ax.set_xticks(range(len(selected)),
                                  [f"{row['integrator'].upper()}\n{row['steps']}"
                                   for row in selected], fontsize=8)
                    if selected:
                        ax.set_title(f"{device.upper()} · {source.replace('_', ' ')} · "
                                     f"chunk {selected[0]['chunk_size']:,}")
                    else:
                        ax.set_title(f"{device.upper()} · {source.replace('_', ' ')}")
                    ax.set_ylabel("Throughput (million particles/s)")
                    ax.set_xlabel("Integrator / steps")
                    ax.grid(axis="y", alpha=0.2)
                    continue
                series: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
                for row in selected:
                    series[(row["integrator"], row["steps"])].append(row)
                for (method, steps), points in sorted(series.items()):
                    points.sort(key=lambda row: row["chunk_size"])
                    xs = np.array([point["chunk_size"] for point in points])
                    ys = np.array([point["particles_per_second"] / 1e6 for point in points])
                    low = np.array([count / max(point["timing_samples_seconds"]) / 1e6 for point in points])
                    high = np.array([count / min(point["timing_samples_seconds"]) / 1e6 for point in points])
                    ax.errorbar(xs, ys, yerr=np.vstack((ys - low, high - ys)),
                                marker=STEP_MARKERS.get(steps, "o"), capsize=3, lw=1.4,
                                color=COLORS[method], markersize=6,
                                alpha=0.65 if steps not in (64, 128) else 1.0,
                                label=f"{method.upper()}/{steps}")
                ax.set_title(f"{device.upper()} · {source.replace('_', ' ')}")
                ax.set_ylabel("Throughput (million particles/s)")
                ax.set_xlabel("Chunk size (particles)")
                if row_index == 0:
                    ax.tick_params(axis="x", labelbottom=True)
                # The default ScalarFormatter expands every six-digit chunk
                # size on the 500k plot, leaving adjacent tick labels jammed
                # together. Compact labels stay legible across all sweeps.
                chunk_scale = max((point["chunk_size"] for point in selected), default=0)
                if chunk_scale >= 1_000_000:
                    ax.xaxis.set_major_formatter(
                        plt.FuncFormatter(lambda value, _: f"{value / 1_000_000:g}M")
                    )
                else:
                    ax.xaxis.set_major_formatter(
                        plt.FuncFormatter(lambda value, _: f"{value / 1_000:g}k")
                    )
                ax.grid(alpha=0.2)
                if series:
                    ax.legend(fontsize=8, ncol=2)
        fig.suptitle(f"Hard propagation throughput · {count:,} source particles", fontsize=15)
        fig.subplots_adjust(hspace=0.42, wspace=0.22, bottom=0.16, top=0.91)
        _footer(fig, "Error bars show the range of timed repeats; missing bars mean one repeat", records)
        outputs += _save(fig, output_dir / f"throughput_{count}")
    return outputs


def plot_inverse(records: list[tuple[Path, dict[str, Any]]], output_dir: Path) -> list[Path]:
    by_count: dict[int, list[dict[str, Any]]] = defaultdict(list)
    records_by_count: dict[int, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for path, record in records:
        if "fits" not in record or "configuration" not in record:
            continue
        status = record.get("status")
        if status not in (None, "complete"):
            warnings.warn(
                f"Skipping inverse record with status={status!r}; incomplete checkpoints are not plotted as final results",
                RuntimeWarning,
            )
            continue
        count = record["configuration"]["particles"]
        device = record["environment"]["device"]
        records_by_count[count].append((path, record))
        for fit in record["fits"]:
            by_count[count].append({
                "device": device,
                "dtype": record["configuration"].get("dtype"),
                "max_iterations": record["configuration"].get("max_iterations"),
                **fit,
            })
        for fit in record.get("fine_optimizer_baseline", []):
            by_count[count].append({
                "device": device,
                "dtype": record["configuration"].get("dtype"),
                "max_iterations": record["configuration"].get("max_iterations"),
                "is_fine_reference": True,
                **fit,
            })
    outputs = []
    for count, rows in sorted(by_count.items()):
        campaign_records = records_by_count[count]
        fig, axes = plt.subplots(1, 3, figsize=(19, 6.1))
        candidates = [row for row in rows if not row.get("is_fine_reference")]
        max_iterations = max((row.get("max_iterations") or 0 for row in candidates), default=0)
        cap_count = sum(row.get("optimizer_stop_reason") == "max_iterations" for row in candidates)
        early_count = sum(
            row.get("optimizer_converged_by_gradient_tolerance") is False
            and row.get("optimizer_stop_reason") != "max_iterations"
            for row in candidates
        )
        tolerance_count = sum(row.get("optimizer_converged_by_gradient_tolerance") is True
                              for row in candidates)
        labelled_candidates: set[tuple[int, str, int]] = set()
        reference_label_drawn = False
        rightmost_elapsed = max((row["optimizer_elapsed_seconds"] for row in rows), default=1)
        for row in rows:
            method, steps = row["integrator"], row["steps"]
            color = COLORS.get(method, "#555555")
            is_reference = row.get("is_fine_reference", False)
            marker = "*" if is_reference else ("o" if row["device"] == "cpu" else "s")
            elapsed = row["optimizer_elapsed_seconds"]
            trace = row.get("held_out_trace_metrics_at_fine_resolution") or row["trace_metrics_vs_fine_target"]
            parameter_delta = row.get("parameter_delta_vs_fine_fit")
            if parameter_delta is None:
                # Older complete records may lack the candidate-versus-fine
                # comparison. Leave those bias panels blank rather than
                # silently substituting absolute truth error.
                values = (max(trace["trace_relative_l2"], 1e-12), None, None)
            else:
                values = (
                    max(trace["trace_relative_l2"], 1e-12),
                    max(abs(parameter_delta["source_y_offset_mm"]) * 1e3, 1e-8),
                    max(abs(parameter_delta["voltage_V"]), 1e-8),
                )
            converged = row.get("optimizer_converged_by_gradient_tolerance")
            stop_reason = row.get("optimizer_stop_reason")
            iteration_cap = stop_reason == "max_iterations"
            if is_reference:
                facecolor, edgecolor, linewidth = "white", "#111111", 1.35
            elif iteration_cap:
                # Keep the integrator color visible as the marker fill; the
                # larger red outline below carries the iteration-cap status.
                facecolor, edgecolor, linewidth = color, color, 1.0
            elif converged is True:
                facecolor, edgecolor, linewidth = color, color, 1.0
            elif converged is False:
                facecolor, edgecolor, linewidth = "none", color, 1.8
            else:
                facecolor, edgecolor, linewidth = "#bdbdbd", "#555555", 1.0
            for panel, (ax, value) in enumerate(zip(axes, values)):
                if value is None:
                    continue
                ax.scatter(elapsed, value, facecolors=facecolor, edgecolors=edgecolor,
                           linewidths=linewidth, marker=marker,
                           s=145 if is_reference else 64,
                           zorder=5 if is_reference else 3)
                if iteration_cap:
                    ax.scatter(elapsed, value, facecolors="none", edgecolors="#c62828",
                               linewidths=2.0, marker=marker, s=112, zorder=4)
                if is_reference:
                    if panel == 0 and not reference_label_drawn:
                        ax.annotate("DOP853/64 fine fit", (elapsed, value),
                                    xytext=(7, 9), textcoords="offset points",
                                    fontsize=8, color="#222222", ha="left",
                                    arrowprops={"arrowstyle": "-", "color": "#555555",
                                                "lw": 0.8, "shrinkA": 2, "shrinkB": 5})
                        reference_label_drawn = True
                else:
                    point_key = (panel, method, steps)
                    if point_key not in labelled_candidates:
                        dx = -8 if elapsed >= rightmost_elapsed * 0.75 else 7
                        ax.annotate(f"{method.upper()}/{steps}", (elapsed, value),
                                    xytext=(dx, 7),
                                    ha="right" if dx < 0 else "left", va="bottom",
                                    textcoords="offset points", fontsize=7.5, color=color,
                                    arrowprops={"arrowstyle": "-", "color": color,
                                                "lw": 0.7, "alpha": 0.75,
                                                "shrinkA": 2, "shrinkB": 5},
                                    annotation_clip=False)
                        labelled_candidates.add(point_key)
        panel_labels = ("Held-out trace relative L2", "|Source offset bias vs fine fit| (µm)",
                        "|Voltage bias vs fine fit| (V)")
        for ax, ylabel in zip(axes, panel_labels):
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Optimizer time (s)")
            ax.set_ylabel(ylabel)
            ax.margins(x=0.28, y=0.24)
            tick_values = (100, 200, 500) if count < 100_000 else (1000, 2000, 5000)
            ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(tick_values))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda value, _: f"{value:g}" if value < 1000 else f"{value / 1000:g}k"
            ))
            ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs="auto"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.grid(alpha=0.25, which="major")
            ax.grid(alpha=0.10, which="minor", axis="y")
            ax.tick_params(axis="x", labelsize=8)
        chunk_sizes = sorted({
            int(value)
            for _, record in campaign_records
            if (value := (record.get("run_signature", {}).get("chunk_size")
                          or record.get("configuration", {}).get("chunk_size"))) is not None
        })
        chunk_label = (f"{chunk_sizes[0]:,}-row chunks" if len(chunk_sizes) == 1 else
                       f"chunks {', '.join(f'{size:,}' for size in chunk_sizes)}" if chunk_sizes else
                       "chunk size unrecorded")
        fig.suptitle(
            f"Inverse fit accuracy versus cost · {count:,} particles · {chunk_label}",
            fontsize=15,
        )
        handles = [plt.Line2D([], [], color=color, marker="o", ls="", label=name.upper())
                   for name, color in COLORS.items()]
        handles.extend(plt.Line2D([], [], color="#333333", marker=marker, ls="",
                                  markerfacecolor="white", label=device.upper())
                       for device, marker in (("cpu", "o"), ("cuda", "s"))
                       if any(row["device"] == device and not row.get("is_fine_reference")
                              for row in rows))
        handles.append(plt.Line2D([], [], color="#111111", marker="*", ls="",
                                  markerfacecolor="white", markersize=11,
                                  label="DOP853/64 fine-fit reference"))
        handles.extend((
            plt.Line2D([], [], color="#555555", marker="o", ls="", label="Gradient tolerance met"),
            plt.Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="#c62828",
                       markeredgewidth=2.1, ls="", label="Iteration cap reached"),
            plt.Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="#555555",
                       markeredgewidth=1.8, ls="", label="Stopped before cap; tolerance not met"),
        ))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925),
                   ncol=4, fontsize=7.2)
        if early_count:
            status_caption = (f"{early_count} candidate fits stopped before the {max_iterations}-iteration cap; "
                              f"{tolerance_count} met gradient tolerance")
        elif cap_count:
            status_caption = (f"{cap_count} candidate fits reached the {max_iterations}-iteration cap; "
                              f"{tolerance_count} met gradient tolerance")
        else:
            status_caption = f"{tolerance_count} candidate fits met gradient tolerance"
        fig.subplots_adjust(wspace=0.36, bottom=0.22, top=0.78)
        _footer(fig, f"{status_caption}. Zero values use a small plotting floor.", campaign_records)
        outputs += _save(fig, output_dir / f"inverse_{count}")
    return outputs


def plot_production_tradeoff(
    accuracy_records: list[tuple[Path, dict[str, Any]]],
    throughput_records: list[tuple[Path, dict[str, Any]]],
    output_dir: Path,
    production_particles: int = 100_000,
) -> list[Path]:
    """Combine 10k accuracy and best available chunked production timings.

    Accuracy is measured against the finest (4096-step RK4) reference in each
    accuracy record. Throughput is the best measured chunk size per
    (source, device, integrator, steps) across the supplied records matching
    ``production_particles``.
    """
    accuracy_rows = _accuracy_rows(accuracy_records)
    best_throughput: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for _, record in throughput_records:
        if record.get("benchmark") != "Chunked production hard-propagation throughput":
            continue
        for row in record.get("runs", []):
            if row.get("total_particles") != production_particles:
                continue
            # The contact accuracy diagnostic calls this source interior_wall;
            # the 100k throughput campaign calls the same beamlet near_wall.
            source = {"near_wall": "interior_wall"}.get(row["source_mode"], row["source_mode"])
            key = (row["device"], source, row["integrator"], row["steps"])
            previous = best_throughput.get(key)
            if previous is None or row["particles_per_second"] > previous["particles_per_second"]:
                best_throughput[key] = {
                    **row,
                    "throughput_mismatch": (
                        (row.get("collision_id_parity_to_rk4_128") or {}).get(
                            "same_collision_ids_and_kinds"
                        ) is False
                    ),
                }

    # Keep the typical beam paired only with the aperture-matched accuracy
    # source. The older typical_no_aperture records are excluded by name.
    plotted: dict[str, list[dict[str, Any]]] = {"interior_wall": [], "typical": []}
    for row in accuracy_rows:
        source = row["source"]
        if source not in plotted:
            continue
        timing = best_throughput.get((row["device"], source, row["integrator"], row["steps"]))
        if timing is None:
            continue
        plotted[source].append({**row, "timing": timing})

    if not any(plotted.values()):
        return []

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), squeeze=False)
    panel_sources = ("interior_wall", "typical")
    panel_titles = {
        "interior_wall": "Interior wall contacts · near-wall source",
        "typical": "Hard laser trace · typical beam with entrance aperture",
    }
    y_label = {
        "interior_wall": "Maximum interior contact error (µm)",
        "typical": "Hard binned detector-trace relative L2 error (%)",
    }
    for row_index, source in enumerate(panel_sources):
        for column, device in enumerate(("cpu", "cuda")):
            ax = axes[row_index, column]
            selected = [
                row for row in plotted[source]
                if row["device"] == device
            ]
            selected.sort(key=lambda row: (row["integrator"], row["steps"]))
            plotted_y = []
            for index, row in enumerate(selected):
                timing = row["timing"]
                x = timing["particles_per_second"] / 1e6
                mismatch = bool(row["hit_mismatches"] or timing.get("throughput_mismatch"))
                if source == "interior_wall":
                    raw_y = row["max_m"]
                    if raw_y is None:
                        continue
                    y = max(raw_y * 1e6, 1e-4)
                else:
                    if row["trace_l2"] is None:
                        continue
                    y = 100 * row["trace_l2"]
                plotted_y.append(y)

                color = COLORS.get(row["integrator"], "#555555")
                ax.scatter(x, y, color=color, marker="o", s=48, alpha=0.9,
                           edgecolors="white", linewidths=0.6, zorder=3)
                if mismatch:
                    ax.scatter(x, y, color="#c62828", marker="x", s=78,
                               linewidths=1.8, zorder=4)

                point_key = (row["integrator"], row["steps"])
                if source == "typical" and y == 0:
                    # Hard binned traces often compare exactly. Stagger the
                    # short step labels in compact, connected lanes above zero.
                    zero_offsets = {
                        "cpu": {
                            ("dop853", 32): (-6, 12),
                            ("dop853", 64): (-6, 24),
                            ("dop853", 128): (-6, 12),
                            ("rk4", 64): (7, 24),
                            ("rk4", 128): (7, 44),
                            ("rk4", 256): (7, 34),
                        },
                        "cuda": {
                            ("dop853", 32): (-6, 12),
                            ("dop853", 64): (-6, 24),
                            ("dop853", 128): (-6, 12),
                            ("rk4", 64): (7, 24),
                            ("rk4", 128): (7, 44),
                            ("rk4", 256): (7, 34),
                        },
                    }
                    dx, dy = zero_offsets[device].get(point_key, (5, 8))
                else:
                    # Close CUDA contacts receive different sides of their
                    # markers; CPU uses a similar layout to keep clusters open.
                    contact_offsets = {
                        "cpu": {
                            ("dop853", 16): (5, 8),
                            ("dop853", 32): (5, 8),
                            ("dop853", 64): (5, 10),
                            ("dop853", 128): (-6, 10),
                            ("rk4", 64): (-6, -13),
                            ("rk4", 128): (6, 9),
                            ("rk4", 256): (7, -11),
                        },
                        "cuda": {
                            ("dop853", 16): (5, 8),
                            ("dop853", 32): (-6, -13),
                            ("dop853", 64): (5, 9),
                            ("dop853", 128): (-7, 13),
                            ("rk4", 64): (6, -13),
                            ("rk4", 128): (6, 9),
                            ("rk4", 256): (7, -11),
                        },
                    }
                    dx, dy = contact_offsets[device].get(point_key, (5, 8))
                label = str(row["steps"])
                ax.annotate(label, (x, y), xytext=(dx, dy),
                            textcoords="offset points", fontsize=8, color=color,
                            fontweight="medium", ha="left" if dx > 0 else "right",
                            va="bottom" if dy >= 0 else "top",
                            arrowprops={"arrowstyle": "-", "color": color,
                                        "lw": 0.75, "alpha": 0.7,
                                        "shrinkA": 2, "shrinkB": 5})

            if source == "interior_wall":
                ax.set_yscale("log")
                ax.set_ylim(bottom=1e-4)
                if plotted_y:
                    ax.set_ylim(top=max(plotted_y) * 3)
            else:
                ax.set_ylim(bottom=-0.035,
                            top=max(0.25, max(plotted_y, default=0.0) * 1.5))
            ax.set_title(f"{device.upper()} · {panel_titles[source]}", fontsize=10)
            ax.set_xlabel(
                f"Throughput (million particles/s; {production_particles:,}-ray timing)"
            )
            ax.set_ylabel(y_label[source])
            ax.grid(alpha=0.22, which="both")
            ax.margins(x=0.28)

    method_handles = [
        plt.Line2D([], [], color=color, marker="o", ls="", label=name.upper())
        for name, color in COLORS.items()
    ]
    method_handles.append(plt.Line2D([], [], color="#c62828", marker="x", ls="",
                                      markersize=7, markeredgewidth=1.8,
                                      label="Collision-ID mismatch"))
    fig.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=3, fontsize=8)
    fig.suptitle("Production solver accuracy and throughput", y=0.995, fontsize=15)
    timing_runs = [
        row for _, record in throughput_records
        for row in record.get("runs", [])
        if row.get("total_particles") == production_particles
    ]
    repeat_counts = sorted({len(row.get("timing_samples_seconds", [])) for row in timing_runs})
    warmup_counts = sorted({row.get("warmups") for row in timing_runs if row.get("warmups") is not None})
    repeats_label = ", ".join(map(str, repeat_counts)) if repeat_counts else "unrecorded"
    warmups_label = ", ".join(map(str, warmup_counts)) if warmup_counts else "unrecorded"
    fig.text(0.5, 0.965,
             "Accuracy: 10,000-ray samples vs 4,096-step RK4 reference  ·  "
             f"Timing: {production_particles:,}-ray full propagation; fastest measured chunk per method/source/device",
             ha="center", va="top", fontsize=8, color="#444444")
    fig.subplots_adjust(hspace=0.42, wspace=0.3, top=0.88, bottom=0.19)
    foot_records = accuracy_records + throughput_records
    fig.text(0.5, 0.087,
             f"Timing records: {warmups_label} warmup(s), {repeats_label} timed repeat(s) per setting; "
             "the fastest chunk is selected from measured settings.",
             ha="center", va="bottom", fontsize=8, color="#555555")
    if production_particles == 1_000_000:
        diagnostic_note = (
            "1m near-wall diagnostic: DOP853/64 missed two fine-confirmed grazing contacts. "
            "Separate 100k check: RK4/128 missed one grazing contact."
        )
    else:
        diagnostic_note = (
            "Separate 100k near-wall check: RK4/128 missed one grazing contact."
        )
    fig.text(0.5, 0.066, diagnostic_note,
             ha="center", va="bottom", fontsize=8, color="#555555")
    fig.text(0.5, 0.045,
             f"{_hardware(foot_records)}  |  {_dtype_label(foot_records)}",
             ha="center", va="bottom", fontsize=8, color="#444444")
    fig.text(0.5, 0.023,
             "Numbers give step counts (integrator by color); x uses the best tested chunk. Untimed pairs are omitted. "
             "Red × marks collision-ID differences in accuracy or throughput validation; traces use hard binning. "
             "Timings describe this recorded hardware.",
             ha="center", va="bottom", fontsize=7, color="#555555")
    base_name = (
        "production_tradeoff" if production_particles == 100_000
        else f"production_tradeoff_{production_particles}"
    )
    return _save(fig, output_dir / base_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accuracy", type=Path, nargs="*", default=[])
    parser.add_argument("--throughput", type=Path, nargs="*", default=[])
    parser.add_argument("--inverse", type=Path, nargs="*", default=[])
    parser.add_argument("--production-tradeoff", action="store_true",
                        help="write one 10k-accuracy vs production-throughput figure")
    parser.add_argument("--production-particles", type=int, default=100_000,
                        help="particle count for production-tradeoff timing (default: 100000)")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()
    if not args.accuracy and not args.throughput and not args.inverse:
        parser.error("provide at least one results file")
    if args.production_tradeoff and (not args.accuracy or not args.throughput):
        parser.error("--production-tradeoff requires both --accuracy and --throughput inputs")
    inputs = args.accuracy + args.throughput + args.inverse
    records = _read(inputs)
    output_dir = args.output_dir
    outputs = []
    if args.production_tradeoff:
        accuracy_records = _read(args.accuracy)
        throughput_records = _read(args.throughput)
        outputs += plot_production_tradeoff(
            accuracy_records, throughput_records, output_dir, args.production_particles
        )
    else:
        outputs += plot_accuracy(records, output_dir) if args.accuracy else []
        outputs += plot_throughput(records, output_dir) if args.throughput else []
        outputs += plot_inverse(records, output_dir) if args.inverse else []
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "plot_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "matplotlib_version": matplotlib.__version__,
        "inputs": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in inputs],
        "outputs": [str(path) for path in outputs],
        "hardware_caption": _hardware(records),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "plot-manifest.json"
    manifest = _merge_manifest_history(manifest_path, manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Wrote", *(str(path) for path in outputs), sep="\n  ")


if __name__ == "__main__":
    main()
