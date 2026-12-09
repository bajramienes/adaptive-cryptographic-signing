"""Generate vector figures from complete full-mode signing benchmark CSVs."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

PROFILES = ("steady", "bursty", "mixed")
METHODS = ("per_message", "fixed", "deadline_aware", "ppo", "sac", "td3")
LABELS = ("Per-message", "Fixed-size", "Deadline-aware", "PPO", "SAC", "TD3")
DRL_SEEDS = ("11", "25", "125")
TRACE_SEEDS = ("100000", "100001", "100002")
METRICS = (
    "crypto_cpu_ms_per_1000", "policy_cpu_ms_per_1000",
    "signatures_per_1000", "p95_ack_ms", "deadline_miss_pct",
)
CONTAINER_METRICS = (
    "runner_cpu_ms_per_1000", "gateway_cpu_ms_per_1000",
)
COLORS = ("#666666", "#E69F00", "#9063A8", "#C33C3C", "#008854", "#0072B2")


def load_results(path, metrics=METRICS):
    expected = {
        (profile, method, trace, seed)
        for profile in PROFILES
        for method in METHODS
        for trace in TRACE_SEEDS
        for seed in (DRL_SEEDS if method in METHODS[3:] else ("",))
    }
    records = {}
    verified = {}
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                key = tuple(row[field].strip()
                            for field in ("profile", "method", "trace_seed", "seed"))
                if key in records or key not in expected:
                    raise ValueError(f"Duplicate or unexpected trial {key}")
                count = int(row["verified"])
                if float(row["offered_seconds"]) != 60 or count < 1:
                    raise ValueError(f"Invalid replay duration or message count in {key}")
                workload = (key[0], key[2])
                if verified.setdefault(workload, count) != count:
                    raise ValueError(f"Mismatched message counts for trace {workload}")
                values = {metric: float(row[metric]) for metric in metrics}
                if any(not math.isfinite(v) or v < 0 for v in values.values()):
                    raise ValueError(f"Invalid metric in trial {key}")
                if values.get("deadline_miss_pct", 0) > 100:
                    raise ValueError(f"Invalid deadline-miss percentage in {key}")
                records[key] = values
    except (KeyError, AttributeError) as error:
        raise ValueError(f"Invalid benchmark CSV format: {error}") from error
    if missing := expected - records.keys():
        raise ValueError(f"Missing {len(missing)} of 108 full-mode trials. "
                         f"First missing trial: {min(missing)}")
    return records


def summarize(records, metrics=METRICS):
    summary = {}
    for profile in PROFILES:
        for method in METHODS:
            seeds = DRL_SEEDS if method in METHODS[3:] else ("",)
            # Average across policies on each matched trace, then across traces.
            summary[profile, method] = {
                metric: mean(
                    mean(records[profile, method, trace, seed][metric] for seed in seeds)
                    for trace in TRACE_SEEDS
                )
                for metric in metrics
            }
    return summary


def style_axis(axis, label):
    axis.set_ylabel(label)
    axis.set_ylim(bottom=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DCE3EB", linewidth=0.5)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))


def draw_profiles(summary, stem, ylabel, metric, stacked=None):
    is_deadline_plot = metric == "deadline_miss_pct"
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.05), sharey=True)
    fig.subplots_adjust(left=0.10, bottom=0.31 if stacked else 0.24,
                        right=0.99, top=0.86, wspace=0.14)
    positions = list(range(len(METHODS)))
    if is_deadline_plot:
        maximum = max(summary[p, m][metric] for p in PROFILES for m in METHODS)
    for axis, profile in zip(axes, PROFILES):
        primary = [summary[profile, method][metric] for method in METHODS]
        axis.bar(positions, primary, color=COLORS, width=0.67)
        if stacked:
            secondary_metric, _, _ = stacked
            secondary = [summary[profile, method][secondary_metric] for method in METHODS]
            axis.bar(positions, secondary, bottom=primary, color=COLORS,
                     edgecolor="white", hatch="///", linewidth=0.45, width=0.67)
        if is_deadline_plot:
            for position, value in enumerate(primary):
                if value == 0:
                    axis.plot(position, 0, "_", color=COLORS[position],
                              markersize=7, clip_on=False, zorder=4)
                axis.annotate(f"{value:.3g}%" if value else "0%",
                              (position, value), xytext=(0, 4),
                              textcoords="offset points", ha="center",
                              va="bottom", fontsize=6, color=COLORS[position])
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))
        axis.set_xticks([])
        axis.set_xlim(-0.6, len(METHODS) - 0.4)
        axis.set_title(profile.title())
        style_axis(axis, "")
    axes[0].set_ylabel(ylabel)
    if is_deadline_plot:
        axes[0].set_ylim(0, maximum * 1.26 if maximum else 0.1)
    handles = [Patch(facecolor=color, label=label) for color, label in zip(COLORS, LABELS)]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.105 if stacked else 0.035),
               columnspacing=1.15, handlelength=1.35)
    if stacked:
        _, primary_label, secondary_label = stacked
        layers = [
            Patch(facecolor="#687789", label=primary_label),
            Patch(facecolor="#687789", edgecolor="white", hatch="///",
                  label=secondary_label),
        ]
        fig.legend(handles=layers, loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.015), handlelength=1.35)
    save(fig, stem)


def write_figures(summary, output, container_summary=None):
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    draw_profiles(summary, output / "fig02_signature_count",
                  "Signatures / 1,000 messages", "signatures_per_1000")
    draw_profiles(summary, output / "fig03_cpu_cost",
                  "CPU time (ms / 1,000 messages)", "crypto_cpu_ms_per_1000",
                  ("policy_cpu_ms_per_1000", "Sign + verify", "Policy inference"))
    draw_profiles(summary, output / "fig04_ack_latency",
                  "Mean p95 latency (ms)", "p95_ack_ms")
    draw_profiles(summary, output / "fig05_deadline_misses",
                  "Deadline misses (%)", "deadline_miss_pct")
    if container_summary is not None:
        draw_profiles(container_summary, output / "fig06_container_cpu",
                      "CPU time (ms / 1,000 messages)", CONTAINER_METRICS[0],
                      (CONTAINER_METRICS[1], "Runner container", "Gateway container"))


def save(figure, stem):
    for extension in ("pdf", "svg"):
        figure.savefig(stem.with_suffix(f".{extension}"))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", help="Path to the full comparison CSV")
    parser.add_argument("--output", type=Path, default=Path("charts"))
    parser.add_argument(
        "--container-csv", type=Path,
        help="Optional full instrumented replay CSV with trial identifiers, verified "
             "and offered_seconds, runner_cpu_ms_per_1000, and gateway_cpu_ms_per_1000",
    )
    args = parser.parse_args()
    source = args.csv
    if source is None:
        candidates = list(Path("results/full/comparison").glob("*.csv"))
        if len(candidates) != 1:
            parser.error("Specify a CSV path explicitly when there is no unique "
                         "file in results/full/comparison.")
        source = candidates[0]
    try:
        records = load_results(source)
        container_summary = None
        if args.container_csv is not None:
            container_records = load_results(args.container_csv, CONTAINER_METRICS)
            container_summary = summarize(container_records, CONTAINER_METRICS)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    write_figures(summarize(records), args.output, container_summary)
    print(f"Plotted {len(records)} matched trials from {source} into {args.output}.")


if __name__ == "__main__":
    main()
