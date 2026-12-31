"""Generate animated GIFs of circle formation and emergent community formation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
from PIL import Image

from experiments import (
    COMMUNITY, FINAL_COLOR, INITIAL_COLOR, RESULTS_DIR, RUNS, SCALABILITY, SEED, TARGET_COLOR,
    UNINFORMED_COLOR, BLUE, community_example, run_trials,
)
from swarm import SimulationResult, simulate

RECORD_EVERY = 20


def animate_run(
    result: SimulationResult, path: Path, title: str, fps: int = 20,
    hold_seconds: float = 2.5, show_links: bool = False, dpi: int = 90,
) -> None:
    """Render a side-by-side GIF of the arena and circularity error."""
    p = result.params
    fig, (ax, ax_err) = plt.subplots(
        1, 2, figsize=(11, 5.2), dpi=dpi, gridspec_kw={"width_ratios": [1, 1.2]}
    )
    fig.suptitle(title, fontsize=12)

    ax.set_xlim(0, p.arena)
    ax.set_ylim(0, p.arena)
    ax.set_aspect("equal")
    ax.set_xlabel("X-World (unit)")
    ax.set_ylabel("Y-World (unit)")
    ax.grid(alpha=0.35)
    ax.scatter(*result.initial_positions.T, s=12, c=INITIAL_COLOR, alpha=0.3, lw=0, label="initial")
    ax.add_patch(Circle(p.target, p.radius, fill=False, ls="--", lw=0.8, color="0.6"))
    links = LineCollection([], colors="0.55", linewidths=0.5, alpha=0.5, zorder=2)
    if show_links:
        ax.add_collection(links)
    robots = ax.scatter(*result.frame_positions[0].T, s=30, edgecolors="k", linewidths=0.5, zorder=4)
    ax.plot(*p.target, "s", ms=10, mfc=TARGET_COLOR, mec="red", mew=0.8, zorder=5)
    fig.legend(
        handles=[
            plt.Line2D([], [], ls="", marker="o", mfc=FINAL_COLOR, mec="k", label="knows target"),
            plt.Line2D([], [], ls="", marker="o", mfc=UNINFORMED_COLOR, mec="k", label="target unknown"),
            plt.Line2D([], [], ls="", marker="o", mfc=INITIAL_COLOR, mec="none", alpha=0.4, label="initial position"),
            plt.Line2D([], [], ls="", marker="s", mfc=TARGET_COLOR, mec="red", label="target"),
        ],
        loc="lower center", ncol=4, fontsize=9, frameon=False,
    )

    c_err = result.circularity_error
    ax_err.set_xlim(0, p.iterations)
    ax_err.set_ylim(0, max(c_err.max(), 1.0) * 1.08)
    ax_err.set_xlabel("Iterations")
    ax_err.set_ylabel(r"$C_{err}$")
    ax_err.set_title("Circularity error", fontsize=10)
    ax_err.grid(alpha=0.35)
    (err_line,) = ax_err.plot([], [], color=BLUE, lw=1.3)
    (err_dot,) = ax_err.plot([], [], "o", color=BLUE, ms=5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    frames = []
    for t, pos, knows in zip(result.frame_iterations, result.frame_positions, result.frame_knows):
        robots.set_offsets(pos)
        robots.set_facecolors(np.where(knows[:, None], _rgb(FINAL_COLOR), _rgb(UNINFORMED_COLOR)))
        if show_links:
            i, j = np.nonzero(np.triu(np.linalg.norm(pos[:, None] - pos[None], axis=-1) <= p.comm_range, 1))
            links.set_segments(np.stack([pos[i], pos[j]], axis=1))
        ax.set_title(f"iteration {t:4d}   |   {knows.sum()}/{p.n_robots} robots know the target", fontsize=10)
        err_line.set_data(np.arange(t + 1), c_err[: t + 1])
        err_dot.set_data([t], [c_err[t]])
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)

    durations = [round(1000 / fps)] * (len(frames) - 1) + [round(1000 * hold_seconds)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


def _rgb(color: str) -> np.ndarray:
    return np.array(matplotlib.colors.to_rgba(color))


def main(out_dir: Path = RESULTS_DIR, runs: int = RUNS, seed: int = SEED) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(seed).spawn(runs)

    params = SCALABILITY[50]
    circle = simulate(params, seeds[0], record_every=RECORD_EVERY)
    circle_gif = out_dir / "circle_formation.gif"
    animate_run(
        circle, circle_gif,
        f"Self-organized circle formation: N={params.n_robots}, "
        f"$r^t=r^{{bc}}$={params.sensing_range:g}, D={params.diameter:g}",
    )

    index = community_example(run_trials(COMMUNITY, runs, seed))
    community = simulate(COMMUNITY, seeds[index], record_every=RECORD_EVERY)
    community_gif = out_dir / "community_formation.gif"
    animate_run(
        community, community_gif,
        f"Emergent community formation: N={COMMUNITY.n_robots}, "
        f"$r^t=r^{{bc}}$={COMMUNITY.sensing_range:g}, D={COMMUNITY.diameter:g} (lines: comm. links)",
        show_links=True,
    )
    return [circle_gif, community_gif]


if __name__ == "__main__":
    for gif in main():
        print(f"wrote {gif} ({gif.stat().st_size / 1e6:.1f} MB)")
