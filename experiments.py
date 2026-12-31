"""Run simulation studies and generate plots and summary statistics."""

import csv
import os
from concurrent.futures import Executor, ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.sparse.csgraph import connected_components

from swarm import SimulationResult, SwarmParams, simulate

RUNS = 25
SEED = 2018
RESULTS_DIR = Path(__file__).resolve().parent / "results"
ERRORBAR_EVERY = 100
SUMMARY_ITERATIONS = (100, 500, 1000, 2000, 3000, 5000)

BLUE = "#0072BD"
INITIAL_COLOR = "#E00000"
FINAL_COLOR = "#7CF08C"
UNINFORMED_COLOR = "#B0B0B0"
TARGET_COLOR = "#4CF87A"

SCALABILITY = {n: SwarmParams(n_robots=n) for n in (20, 50, 100)}
SENSING_RANGE = {
    r: SwarmParams(n_robots=50, sensing_range=r, comm_range=r) for r in (5, 20, 50)
}
SENSING_RANGE_FIXED_COMM = {
    r: SwarmParams(n_robots=50, sensing_range=r, comm_range=30) for r in (5, 20, 50)
}
COMMUNITY = SwarmParams(
    n_robots=20, diameter=10, sensing_range=20, comm_range=20, min_distance=4
)


def run_trials(
    params: SwarmParams, runs: int = RUNS, seed: int = SEED, executor: Executor | None = None
) -> list[SimulationResult]:
    """Run independent trials using shared per-trial seeds across scenarios."""
    seeds = np.random.SeedSequence(seed).spawn(runs)
    if executor is None:
        return [simulate(params, s) for s in seeds]
    return list(executor.map(simulate, [params] * runs, seeds))


def count_groups(result: SimulationResult) -> int:
    """Connected components in the final communication graph."""
    pos = result.final_positions
    links = np.linalg.norm(pos[:, None] - pos[None], axis=-1) <= result.params.comm_range
    return connected_components(links, directed=False)[0]


def community_example(results: list[SimulationResult]) -> int:
    """Index of the trial whose final group count is closest to the median."""
    groups = np.array([count_groups(r) for r in results])
    return int(np.argmin(np.abs(groups - np.median(groups))))


def plot_error(ax, results: list[SimulationResult], title: str) -> None:
    errors = np.array([r.circularity_error for r in results])
    mean, std = errors.mean(axis=0), errors.std(axis=0)
    t = np.arange(errors.shape[1])
    ax.plot(t, mean, color=BLUE, lw=1.3)
    marks = t[::ERRORBAR_EVERY]
    ax.errorbar(marks, mean[marks], yerr=std[marks], fmt="none", ecolor=BLUE, elinewidth=1, capsize=2)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Iterations")
    ax.set_ylabel(r"$C_{err}$")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.35)


def plot_positions(ax, result: SimulationResult, title: str, show_initial: bool = True) -> None:
    p = result.params
    known = result.knows_target
    style = dict(s=22, edgecolors="k", linewidths=0.5)
    if show_initial:
        ax.scatter(*result.initial_positions.T, c=INITIAL_COLOR, label="initial", zorder=3, **style)
    ax.scatter(*result.final_positions[known].T, c=FINAL_COLOR, label="final", zorder=4, **style)
    if not known.all():
        ax.scatter(
            *result.final_positions[~known].T, c=UNINFORMED_COLOR,
            label="final (target unknown)", zorder=4, **style,
        )
    ax.add_patch(Circle(p.target, p.radius, fill=False, ls="--", lw=0.8, color="0.6", zorder=1))
    ax.plot(*p.target, "s", ms=9, mfc=TARGET_COLOR, mec="red", mew=0.8, zorder=5, label="target")
    ax.set_xlim(0, p.arena)
    ax.set_ylim(0, p.arena)
    ax.set_aspect("equal")
    ax.set_xlabel("X-World (unit)")
    ax.set_ylabel("Y-World (unit)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.35)


def add_legend(fig, axes) -> None:
    entries = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    fig.legend(entries.values(), entries.keys(), loc="lower center", ncol=len(entries), frameon=False)


def plot_study(
    trials: dict[str, list[SimulationResult]], error_titles: list[str],
    position_titles: list[str], suptitle: str, path: Path,
) -> None:
    fig, axes = plt.subplots(2, len(trials), figsize=(5 * len(trials), 10))
    letters = "abcdefghi"
    for k, (results, e_title, p_title) in enumerate(zip(trials.values(), error_titles, position_titles)):
        plot_error(axes[0, k], results, f"({letters[k]}) {e_title}")
        plot_positions(axes[1, k], results[0], f"({letters[k + len(trials)]}) {p_title}")
    add_legend(fig, axes[1])
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_community(result: SimulationResult, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 6))
    p = result.params
    plot_positions(
        ax, result,
        f"Community formation: N={p.n_robots}, $r^t=r^{{bc}}$={p.sensing_range:g}, D={p.diameter:g}",
        show_initial=False,
    )
    add_legend(fig, [ax])
    fig.suptitle("Fig. 3: Community Formation", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summarize(name: str, results: list[SimulationResult]) -> dict:
    errors = np.array([r.circularity_error for r in results])
    mean, std = errors.mean(axis=0), errors.std(axis=0)
    row = {"scenario": name}
    for t in SUMMARY_ITERATIONS:
        t = min(t, errors.shape[1] - 1)
        row[f"C_err@{t}"] = f"{mean[t]:.1f} ± {std[t]:.1f}"
    row["peak mean C_err"] = f"{mean.max():.1f}"
    row["final informed fraction"] = f"{np.mean([r.knows_target.mean() for r in results]):.2f}"
    return row


def main(out_dir: Path = RESULTS_DIR, runs: int = RUNS, seed: int = SEED) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        def trials_for(scenarios: dict) -> dict:
            return {key: run_trials(params, runs, seed, pool) for key, params in scenarios.items()}

        scal = trials_for(SCALABILITY)
        plot_study(
            scal,
            [f"Circularity error for {n} robots" for n in scal],
            ["Robots initial (red) and final position (green)"] * len(scal),
            f"Fig. 1: Results for the Scalability Study ({runs} runs)",
            out_dir / "fig1_scalability.png",
        )
        summary += [summarize(f"Fig.1 N={n}, r=30", res) for n, res in scal.items()]

        for scenarios, fname, comm in (
            (SENSING_RANGE, "fig2_sensing_range.png", "$r^{bc}=r^t$"),
            (SENSING_RANGE_FIXED_COMM, "fig2_variant_fixed_comm_range.png", "$r^{bc}$=30"),
        ):
            sens = trials_for(scenarios)
            plot_study(
                sens,
                [f"Circularity error for 50 robots\nwith target sensing range {r} ({comm})" for r in sens],
                [f"Robots initial (red) and final position (green)\nfor 50 robots with target sensing range {r}"
                 for r in sens],
                f"Fig. 2: Variation of Target Sensing and Communication Range ({comm}, {runs} runs)",
                out_dir / fname,
            )
            label = "r_bc=r_t" if scenarios is SENSING_RANGE else "r_bc=30"
            summary += [summarize(f"Fig.2 N=50, r_t={r}, {label}", res) for r, res in sens.items()]

        community = run_trials(COMMUNITY, runs, seed, pool)

    groups = np.array([count_groups(r) for r in community])
    plot_community(community[community_example(community)], out_dir / "fig3_community_formation.png")
    summary.append(summarize("Fig.3 N=20, r=20, D=10", community))
    summary[-1]["final groups (mean)"] = f"{groups.mean():.1f}"

    with open(out_dir / "summary.csv", "w", newline="") as f:
        fields = list(dict.fromkeys(k for row in summary for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    return summary


if __name__ == "__main__":
    for row in main():
        print(row)
