"""Create shareable plots from completed source and inverse-gradient runs.

The source figure separates CPU source generation, CPU-to-CUDA transfer, and
full generation-plus-hard-forward timings. NumPy and Torch sources follow the
same distributions and seeds but different RNG streams; the figure makes no
trajectory or solver-parity claim between those samples.

The two gradient figures compare matched one-million-particle two-pass loss and
gradient timings by chunk size at DOP853/16 and DOP853/32. CUDA speedups use
the fastest successful CPU chunk for the same integrator as their reference.
Figures are written as PNG and SVG.

Example after collecting CPU and CUDA source runs and one matched gradient run::

    python benchmarks/plot_source_and_gradient_benchmarks.py \
      --source-cpu-result benchmarks/results/source-generation-500k-1m-cpu.json \
      --source-cuda-result benchmarks/results/source-generation-500k-1m-cuda.json \
      --gradient-result benchmarks/results/inverse-loss-gradient-1m.json \
      --output-dir benchmarks/figures/source-and-gradient
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_figure(fig, output_dir: Path, basename: str) -> None:
    png = output_dir / f"{basename}.png"
    svg = output_dir / f"{basename}.svg"
    fig.savefig(png, dpi=240, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "complete":
        raise SystemExit(f"result is not complete: {path}")
    return value


def _hardware_label(result: dict[str, Any], *, device: str,
                    cpu_name: str | None = None) -> str:
    hardware = result.get("hardware", {})
    if device == "cuda":
        devices = hardware.get("cuda_devices", [])
        name = devices[0].get("name", "CUDA device") if devices else "CUDA device"
        return name
    return cpu_name or hardware.get("cpu_model") or hardware.get("processor") or "CPU"


def _hardware_details(result: dict[str, Any]) -> str:
    hardware = result.get("hardware", {})
    details = []
    ram = hardware.get("host_total_ram_bytes") or hardware.get("system_memory_total_bytes")
    if ram:
        details.append(f"{ram / 2**30:.1f} GiB RAM")
    devices = hardware.get("cuda_devices", [])
    if devices:
        vram = devices[0].get("total_memory_bytes")
        if vram:
            details.append(f"{vram / 2**30:.1f} GiB VRAM")
    if hardware.get("torch"):
        details.append(f"PyTorch {hardware['torch']}")
    return "  |  ".join(details)


def _runs_by_count(result: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(run["particles"]): run for run in result.get("runs", [])}


def _validate_source_pair(cpu: dict[str, Any], cuda: dict[str, Any]) -> list[int]:
    for key in ("seed", "severity", "dtype", "integrator", "steps", "chunk_size"):
        if cpu.get("configuration", {}).get(key) != cuda.get("configuration", {}).get(key):
            raise SystemExit(f"CPU and CUDA source records do not match setting {key!r}")
    cpu_runs, cuda_runs = _runs_by_count(cpu), _runs_by_count(cuda)
    if set(cpu_runs) != set(cuda_runs):
        raise SystemExit("CPU and CUDA source records must contain the same particle counts")
    if cpu.get("code_sha256") != cuda.get("code_sha256"):
        raise SystemExit("CPU and CUDA source records must use identical benchmark/model file hashes")
    return sorted(cpu_runs)


def _bar_panel(ax, counts: list[int], values: dict[str, list[float | None]], *,
               title: str, ylabel: str, colors: dict[str, str],
               scope: str) -> None:
    labels = [f"{count / 1_000_000:g}m" if count >= 1_000_000 else f"{count // 1_000}k"
              for count in counts]
    names = list(values)
    width = min(0.78 / max(1, len(names)), 0.26)
    positions = np.arange(len(counts), dtype=float)
    for index, name in enumerate(names):
        offsets = (index - (len(names) - 1) / 2) * width
        bar_values = [np.nan if value is None else value for value in values[name]]
        bars = ax.bar(positions + offsets, bar_values, width=width * 0.9,
                      label=name, color=colors[name])
        for bar, raw in zip(bars, values[name]):
            if raw is not None and np.isfinite(raw):
                ax.annotate(f"{raw:.2g}s", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7, rotation=90)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(positions, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(value for group in values.values() for value in group
                       if value is not None) * 1.27)
    ax.set_xlabel(scope, fontsize=8, labelpad=8)
    ax.legend(frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.20), ncol=1)


def plot_source(cpu: dict[str, Any], cuda: dict[str, Any], counts: list[int],
                output_dir: Path, cpu_name: str | None) -> None:
    cpu_runs, cuda_runs = _runs_by_count(cpu), _runs_by_count(cuda)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.3))

    _bar_panel(
        axes[0], counts,
        {
            "CPU NumPy": [cpu_runs[n]["methods"]["numpy_cpu"]["generation_only"]["median_seconds"] for n in counts],
            "CPU Torch": [cpu_runs[n]["methods"]["torch_cpu"]["generation_only"]["median_seconds"] for n in counts],
            "CUDA Torch native": [cuda_runs[n]["methods"]["torch_native"]["generation_only"]["median_seconds"] for n in counts],
        },
        title="Source generation only",
        ylabel="Median time (s)",
        colors={"CPU NumPy": "#5678a8", "CPU Torch": "#85a6d0", "CUDA Torch native": "#d7833f"},
        scope="No transfer or propagation",
    )
    _bar_panel(
        axes[1], counts,
        {
            "NumPy CPU → CUDA": [cuda_runs[n]["transfer_only"]["numpy_cpu"]["median_seconds"] for n in counts],
            "Torch CPU → CUDA": [cuda_runs[n]["transfer_only"]["torch_cpu"]["median_seconds"] for n in counts],
        },
        title="Host-to-device transfer only",
        ylabel="Median time (s)",
        colors={"NumPy CPU → CUDA": "#5678a8", "Torch CPU → CUDA": "#85a6d0"},
        scope="Pre-generated full source tensor",
    )
    _bar_panel(
        axes[2], counts,
        {
            "CPU NumPy + CPU forward": [cpu_runs[n]["methods"]["numpy_cpu"]["full_generation_plus_hard_forward"]["median_seconds"] for n in counts],
            "CPU NumPy + CUDA forward": [cuda_runs[n]["methods"]["numpy_cpu"]["full_generation_plus_hard_forward"]["median_seconds"] for n in counts],
            "CUDA Torch native + forward": [cuda_runs[n]["methods"]["torch_native"]["full_generation_plus_hard_forward"]["median_seconds"] for n in counts],
        },
        title="Full generation + hard forward",
        ylabel="Median time (s)",
        colors={"CPU NumPy + CPU forward": "#5678a8", "CPU NumPy + CUDA forward": "#75a879", "CUDA Torch native + forward": "#d7833f"},
        scope="Includes generation and staging where applicable",
    )
    cpu_name = _hardware_label(cpu, device="cpu", cpu_name=cpu_name)
    gpu_name = _hardware_label(cuda, device="cuda")
    fig.suptitle("Initial source and hard-forward performance", y=0.98, fontsize=14)
    fig.text(0.5, 0.92, f"CPU: {cpu_name}    |    CUDA: {gpu_name}",
             ha="center", fontsize=10)
    fig.text(0.5, 0.025,
             "NumPy/Torch samples use different RNG streams; no row-level solver parity claim.  "
             + _hardware_details(cuda), ha="center", fontsize=8)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.82, bottom=0.30, wspace=0.27)
    _save_figure(fig, output_dir, "source-generation-transfer")
    plt.close(fig)


def plot_gradient(result: dict[str, Any], output_dir: Path, parameter_label: str,
                  cpu_name: str | None) -> None:
    selected = [
        case for case in result.get("results", [])
        if case.get("parameter_label") == parameter_label
    ]
    if not selected:
        failures = [case for case in result.get("failures", [])
                    if case.get("parameter_label") == parameter_label]
        raise SystemExit(f"no successful gradient cases for {parameter_label}; recorded failures={len(failures)}")
    cpu = {int(case["chunk_size"]): case for case in selected if case["device"] == "cpu"}
    cuda = {int(case["chunk_size"]): case for case in selected if case["device"] == "cuda"}
    chunks = sorted(set(cpu) | set(cuda))
    figure, ax = plt.subplots(figsize=(10.5, 6.1))
    positions = np.arange(len(chunks), dtype=float)
    width = 0.34
    cpu_times = [cpu[size]["median_seconds"] if size in cpu else np.nan for size in chunks]
    cuda_times = [cuda[size]["median_seconds"] if size in cuda else np.nan for size in chunks]
    cpu_bars = ax.bar(positions - width / 2, cpu_times, width, label="CPU", color="#5678a8")
    cuda_bars = ax.bar(positions + width / 2, cuda_times, width, label="CUDA", color="#d7833f")
    cpu_reference_case = min(cpu.values(), key=lambda case: case["median_seconds"], default=None)
    cpu_reference = cpu_reference_case["median_seconds"] if cpu_reference_case else None
    for bars, data, device_name in ((cpu_bars, cpu, "cpu"), (cuda_bars, cuda, "cuda")):
        for bar, size in zip(bars, chunks):
            if size in data:
                value = data[size]["median_seconds"]
                annotation = f"{value:.0f} s"
                if device_name == "cuda" and cpu_reference is not None:
                    annotation += f"\n{cpu_reference / value:.2f}× vs CPU\nchunk {int(cpu_reference_case['chunk_size']):,}"
                ax.annotate(annotation, (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 5), textcoords="offset points", ha="center",
                            va="bottom", fontsize=8)
    failed_cuda_chunks = {
        int(case["chunk_size"])
        for case in result.get("failures", [])
        if case.get("parameter_label") == parameter_label and case.get("device") == "cuda"
    }
    for index, size in enumerate(chunks):
        if size in failed_cuda_chunks and size not in cuda:
            height = cpu[size]["median_seconds"] if size in cpu else ax.get_ylim()[1] * 0.8
            ax.annotate("CUDA OOM", (positions[index], height), xytext=(0, 14),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, color="#a33b32")
    ax.set_title(f"Matched 1m loss + gradient timing ({parameter_label})")
    ax.set_ylabel("Median two-pass objective time (s)")
    ax.set_xlabel("Chunk size")
    if cpu_reference_case is not None:
        ax.axhline(cpu_reference, color="#5678a8", linestyle="--", linewidth=1.2,
                   alpha=0.85,
                   label=(f"Fastest CPU: chunk {int(cpu_reference_case['chunk_size']):,} "
                          f"({cpu_reference:.1f} s)"))
    ax.set_xticks(positions, [f"{size:,}" for size in chunks])
    ax.set_ylim(0, max(value for value in cpu_times + cuda_times if np.isfinite(value)) * 1.23)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    cpu_name = _hardware_label(result, device="cpu", cpu_name=cpu_name)
    # The gradient schema stores all available devices in one hardware record.
    cuda_devices = result.get("hardware", {}).get("cuda_devices", [])
    gpu_name = cuda_devices[0].get("name", "CUDA device") if cuda_devices else "CUDA device"
    setup = result.get("device_setup", {}).get("cuda", {})
    transfer = setup.get("source_h2d_seconds")
    transfer_text = f"One-time source H2D: {transfer:.3g}s" if transfer is not None else "Source H2D recorded separately"
    fig = ax.figure
    fig.suptitle("Matched one-million-particle loss and gradient", y=0.98, fontsize=14)
    fig.text(0.5, 0.92, f"CPU: {cpu_name}    |    CUDA: {gpu_name}",
             ha="center", fontsize=10)
    fig.text(0.5, 0.025,
             f"Each CUDA speedup uses the fastest CPU chunk for this integrator.  {transfer_text}.  "
             + _hardware_details(result), ha="center", fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.80, bottom=0.16)
    basename = f"inverse-loss-gradient-{parameter_label.replace('/', '-')}"
    _save_figure(fig, output_dir, basename)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cpu-result", type=Path, required=True)
    parser.add_argument("--source-cuda-result", type=Path, required=True)
    parser.add_argument("--gradient-result", type=Path, required=True)
    parser.add_argument("--parameter-labels", nargs="+", default=("dop853/16", "dop853/32"))
    parser.add_argument("--cpu-name", default=None,
                        help="verified CPU model label when the OS reports only a processor ID")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cpu_result = _load(args.source_cpu_result)
    cuda_result = _load(args.source_cuda_result)
    gradient_result = _load(args.gradient_result)
    counts = _validate_source_pair(cpu_result, cuda_result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_source(cpu_result, cuda_result, counts, args.output_dir, args.cpu_name)
    for label in args.parameter_labels:
        plot_gradient(gradient_result, args.output_dir, label, args.cpu_name)
    inputs = {
        "source_cpu_result": args.source_cpu_result,
        "source_cuda_result": args.source_cuda_result,
        "gradient_result": args.gradient_result,
    }
    outputs = [
        args.output_dir / "source-generation-transfer.png",
        args.output_dir / "source-generation-transfer.svg",
    ]
    for label in args.parameter_labels:
        basename = f"inverse-loss-gradient-{label.replace('/', '-')}"
        outputs.extend((args.output_dir / f"{basename}.png", args.output_dir / f"{basename}.svg"))
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "parameter_labels": args.parameter_labels,
        "cpu_name_override": args.cpu_name,
        "inputs": {
            label: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for label, path in inputs.items()
        },
        "outputs": [str(path.resolve()) for path in outputs],
        "plot_script": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__)),
        },
    }
    (args.output_dir / "plot-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote PNG and SVG figures to {args.output_dir}")


if __name__ == "__main__":
    main()
