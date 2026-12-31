"""Run swarm circle-formation experiments and animations.

    uv run main.py            # figures, summary.csv, and GIFs
    uv run main.py figures    # Figs. 1-3 and summary.csv
    uv run main.py gif        # animated GIFs only
    uv run main.py --runs 5   # fewer trials per scenario
"""

import argparse
from pathlib import Path

import animation
import experiments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=("all", "figures", "gif"), default="all")
    parser.add_argument("--runs", type=int, default=experiments.RUNS, help="trials per scenario (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=experiments.SEED, help="master random seed")
    parser.add_argument(
        "--out", type=Path, default=experiments.RESULTS_DIR,
        help="output directory (default: %(default)s)",
    )
    args = parser.parse_args()

    if args.what in ("all", "figures"):
        summary = experiments.main(args.out, args.runs, args.seed)
        columns = list(dict.fromkeys(key for row in summary for key in row))
        print("| " + " | ".join(columns) + " |")
        print("|" + "---|" * len(columns))
        for row in summary:
            print("| " + " | ".join(row.get(c, "") for c in columns) + " |")
        print(f"figures and summary.csv written to {args.out}/")

    if args.what in ("all", "gif"):
        for gif in animation.main(args.out, args.runs, args.seed):
            print(f"wrote {gif} ({gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
