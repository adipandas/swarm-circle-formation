# Swarm Circle Formation

Implementation of the swarm circle-formation from ([PDF](swarm-circle-formation.pdf)):

> Deshpande et al., "Self-Organized Circle Formation around an Unknown Target by a Multi-Robot Swarm using a Local Communication Strategy," *2018 Annual American Control Conference (ACC)*, Milwaukee, WI, 2018, pp. 4409–4413.

A swarm of `N` anonymous, oblivious mobile robots locates an unknown target and forms a circle of diameter `D` around it using only local sensing (range `r^t`) and local broadcast communication (range `r^bc`). Robots carry no IDs, keep no history of past states, and have no central coordinator; robot and target coordinates spread across the swarm through multi-hop relays.

![Circle formation animation](results/circle_formation.gif)

50 robots forming a circle of diameter `D = 50` around the target (`r^t = r^bc = 30`). Robots turn green once they sense the target directly or receive its coordinates through the network.

## Usage

```bash
uv run main.py            # all figures, summary CSV, and animations
uv run main.py figures    # Figs. 1-3 and results/summary.csv
uv run main.py gif        # animated GIFs only
uv run main.py --runs 5   # fewer trials per scenario
```

| File | Description |
|---|---|
| [`swarm.py`](swarm.py) | swarm model, awake/sleep programs, circularity error |
| [`experiments.py`](experiments.py) | numerical studies and plots |
| [`animation.py`](animation.py) | animated GIFs |
| [`main.py`](main.py) | CLI entry point |
| [`swarm-circle-formation.pdf`](swarm-circle-formation.pdf) | ACC 2018 paper |
| [`results/`](results/) | plots, animations, and summary statistics |

## Algorithm

Robots move asynchronously in continuous 2D space. At each iteration, each robot wakes up independently with probability `1/N` and runs the awake program:

1. Sense the target directly if it lies within `r^t`.
2. Listen to robot and target coordinates relayed across its connected communication group, and find the nearest and farthest reachable robots.
3. Move one unit step along the normalized sum of the applicable motion vectors:
   - If the nearest known robot is within `D_n^min`, step away from it; otherwise step toward it.
   - If the target location is known, step away from the target when within `D/2` and toward it otherwise.
   - If the target is still unknown, apply the same `D/2` rule around the midpoint between the nearest and farthest known robots, which pulls uninformed groups together.
   - If no other robots are reachable and the target is unknown, take a random step.
4. Broadcast the new position (and target coordinates, if known), then go back to sleep.

Sleeping robots remain stationary and re-broadcast incoming robot and target coordinates to neighbors within `r^bc` (the sleep program). Because communication is instantaneous relative to robot motion, a broadcast reaches the sender's entire multi-hop connected component within the same step.

Formation accuracy is measured by the circularity error:

```math
C_{err} = \frac{1}{N}\sum_{i=1}^{N} \chi_i \left(D_t^i - \frac{D}{2}\right)^2
```

where `D_t^i` is the distance from robot `i` to the target, and `χ_i = 1` if robot `i` knows the target location (`0` otherwise).

## Simulation setup

| Parameter | Value |
|---|---|
| Arena and target | `100 × 100` area (positions clamped at boundaries), target at `(50, 50)`, uniform random initial positions |
| Horizon and trials | `5000` iterations per run, `25` independent trials per scenario (mean ± std plotted every 100 iterations) |
| Schedule | Asynchronous; each robot wakes with probability `1/N` per iteration and awake robots move in random order |
| Step length | `1.0` unit per move |
| Minimum spacing `D_n^min` | `8` for `D = 50`, `4` for `D = 10` |

## Results

### Scalability (`N = 20, 50, 100`; `r^t = r^bc = 30`; `D = 50`)

![Scalability study](results/fig1_scalability.png)

`C_err` starts near zero while robots are still unaware of the target, jumps up as target coordinates percolate across the communication network, and decays toward zero as robots reach the circle and spread out under `D_n^min`. Convergence takes more iterations as `N` grows because each robot wakes with probability `1/N`; with 100 robots, the ring is still settling at iteration 5000.

Mean `C_err` (± std) over 25 trials:

| Iteration | N = 20 | N = 50 | N = 100 |
|---|---|---|---|
| 100 | 233.9 ± 59.2 | 338.0 ± 52.5 | 363.5 ± 33.1 |
| 500 | 64.7 ± 33.8 | 205.7 ± 38.7 | 292.5 ± 27.1 |
| 1000 | 5.6 ± 8.1 | 100.9 ± 23.0 | 218.3 ± 23.7 |
| 2000 | 1.3 ± 5.0 | 19.8 ± 6.5 | 114.6 ± 15.3 |
| 3000 | 1.3 ± 5.9 | 3.8 ± 1.5 | 56.5 ± 9.8 |
| 5000 | 7.0 ± 24.7* | 0.3 ± 0.2 | 12.6 ± 2.9 |

\* In one `N = 20` trial, a small disconnected subgroup discovered the target near the end of the run, producing a late bump in `C_err` (similar to the smaller bumps around `t ≈ 3000` in panel (a)).

### Sensing and communication range (`N = 50`, `D = 50`)

When both `r^t` and `r^bc` are varied together (`5, 20, 50`), setting both ranges to `5` leaves the communication graph too sparse on the `100 × 100` arena for target coordinates to spread: only about 10% of the robots find the target within 5000 iterations and the full ring never forms, whereas `20` and `50` converge cleanly.

![Sensing and communication range varied together](results/fig2_sensing_range.png)

Keeping the communication range fixed at `r^bc = 30` while varying only `r^t` (`5, 20, 50`) allows target discoveries to propagate across the swarm even at `r^t = 5`, so all 50 robots converge on the circle after a slower, higher-variance transient.

![Sensing range varied with communication range fixed at 30](results/fig2_variant_fixed_comm_range.png)

### Emergent community formation (`N = 20`, `r^t = r^bc = 20`, `D = 10`)

With fewer robots, shorter ranges, and a smaller desired circle, target information does not percolate across the entire arena. Robots that detect or hear about the target form the `D = 10` circle around it, while unreachable subgroups contract into small local communities.

![Emergent community formation](results/community_formation.gif)
