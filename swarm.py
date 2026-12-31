"""Distributed circle formation around an unknown target by a robot swarm.

Implements the asynchronous awake/sleep algorithm from:
A. M. Deshpande, R. Kumar, M. Radmanesh, N. Veerabhadrappa, M. Kumar, and
A. A. Minai, "Self-Organized Circle Formation around an Unknown Target by a
Multi-Robot Swarm using a Local Communication Strategy," ACC 2018.
"""

from dataclasses import dataclass

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class SwarmParams:
    """Simulation parameters for a single swarm scenario."""

    n_robots: int = 50                        # N
    diameter: float = 50.0                    # D: desired circle diameter
    sensing_range: float = 30.0               # r^t: target sensing range
    comm_range: float = 30.0                  # r^bc: communication radius
    min_distance: float = 8.0                 # D_n^min: minimum neighbor spacing
    step: float = 1.0                         # movement step length
    iterations: int = 5000                    # simulated time steps
    arena: float = 100.0                      # side length of square arena
    target: tuple[float, float] = (50.0, 50.0)
    wake_prob: float | None = None            # wake probability per step (None -> 1/N)

    @property
    def radius(self) -> float:
        return self.diameter / 2.0

    @property
    def wake_probability(self) -> float:
        return 1.0 / self.n_robots if self.wake_prob is None else self.wake_prob


def circularity_error(
    positions: np.ndarray, knows_target: np.ndarray, target, diameter: float
) -> float:
    """Mean squared radial error over robots that know the target location."""
    d_t = np.linalg.norm(positions - np.asarray(target, dtype=float), axis=1)
    return float(np.sum(knows_target * (d_t - diameter / 2.0) ** 2) / len(positions))


@dataclass
class SimulationResult:
    params: SwarmParams
    circularity_error: np.ndarray             # length iterations + 1 (index 0 is initial state)
    informed_fraction: np.ndarray             # length iterations + 1
    initial_positions: np.ndarray
    final_positions: np.ndarray
    knows_target: np.ndarray
    frame_iterations: np.ndarray | None = None
    frame_positions: np.ndarray | None = None  # shape (frames, N, 2) when record_every > 0
    frame_knows: np.ndarray | None = None      # shape (frames, N) when record_every > 0


class Swarm:
    """Swarm state and asynchronous awake/sleep update rules."""

    def __init__(self, params: SwarmParams, rng: np.random.Generator):
        self.params = params
        self.rng = rng
        self.target = np.asarray(params.target, dtype=float)
        self.positions = rng.uniform(0.0, params.arena, size=(params.n_robots, 2))
        self.knows_target = np.zeros(params.n_robots, dtype=bool)
        self.iteration = 0
        diff = self.positions[:, None, :] - self.positions[None, :, :]
        self._dist = np.linalg.norm(diff, axis=-1)
        self._links = self._dist <= params.comm_range
        np.fill_diagonal(self._links, False)

    @property
    def links(self) -> np.ndarray:
        return self._links

    def circularity_error(self) -> float:
        return circularity_error(
            self.positions, self.knows_target, self.target, self.params.diameter
        )

    def step(self) -> None:
        """Advance one iteration: wake selected robots and update them in random order."""
        awake = np.flatnonzero(
            self.rng.random(self.params.n_robots) < self.params.wake_probability
        )
        for i in self.rng.permutation(awake):
            self._awake_program(int(i))
        self.iteration += 1

    def _group(self, i: int) -> np.ndarray:
        """Connected component of robot i in the communication graph."""
        seen = np.zeros(self.params.n_robots, dtype=bool)
        seen[i] = True
        frontier = seen.copy()
        while True:
            new = self._links[frontier].any(axis=0) & ~seen
            if not new.any():
                return seen
            seen |= new
            frontier = new

    def _share_target(self, group: np.ndarray) -> None:
        if self.knows_target[group].any():
            self.knows_target[group] = True

    def _random_direction(self) -> np.ndarray:
        angle = self.rng.uniform(0.0, 2.0 * np.pi)
        return np.array([np.cos(angle), np.sin(angle)])

    def _unit(self, v: np.ndarray) -> np.ndarray:
        norm = np.hypot(v[0], v[1])
        return self._random_direction() if norm < _EPS else v / norm

    def _away_if_within(self, x: np.ndarray, point: np.ndarray, threshold: float) -> np.ndarray:
        towards = self._unit(point - x)
        return -towards if np.hypot(*(point - x)) <= threshold else towards

    def _awake_program(self, i: int) -> None:
        p = self.params
        x = self.positions[i].copy()

        if np.hypot(*(x - self.target)) <= p.sensing_range:
            self.knows_target[i] = True

        # Multi-hop coordinate and target relay across the connected group.
        group = self._group(i)
        self._share_target(group)
        group[i] = False
        others = np.flatnonzero(group)

        direction = np.zeros(2)
        if others.size:
            d = self._dist[i, others]
            nearest = self.positions[others[np.argmin(d)]]
            farthest = self.positions[others[np.argmax(d)]]
            direction += self._away_if_within(x, nearest, p.min_distance)
        if self.knows_target[i]:
            direction += self._away_if_within(x, self.target, p.radius)
        elif others.size:
            midpoint = 0.5 * (nearest + farthest)
            direction += self._away_if_within(x, midpoint, p.radius)
        else:
            direction = self._random_direction()

        norm = np.hypot(*direction)
        # Opposing rule vectors can cancel out; stay put if net direction is zero.
        if norm > _EPS:
            x = np.clip(x + p.step * direction / norm, 0.0, p.arena)
            self._move(i, x)

        # Relay target coordinates across any links formed after moving.
        self._share_target(self._group(i))

    def _move(self, i: int, x: np.ndarray) -> None:
        self.positions[i] = x
        d = np.linalg.norm(self.positions - x, axis=1)
        self._dist[i, :] = d
        self._dist[:, i] = d
        link = d <= self.params.comm_range
        link[i] = False
        self._links[i, :] = link
        self._links[:, i] = link


def simulate(
    params: SwarmParams,
    seed: int | np.random.SeedSequence | None = None,
    record_every: int = 0,
) -> SimulationResult:
    """Run one trial; record positions every ``record_every`` steps if > 0."""
    swarm = Swarm(params, np.random.default_rng(seed))
    initial = swarm.positions.copy()
    c_err = np.empty(params.iterations + 1)
    informed = np.empty(params.iterations + 1)
    frames_it, frames_pos, frames_knows = [], [], []

    for t in range(params.iterations + 1):
        if t > 0:
            swarm.step()
        c_err[t] = swarm.circularity_error()
        informed[t] = swarm.knows_target.mean()
        if record_every and (t % record_every == 0 or t == params.iterations):
            frames_it.append(t)
            frames_pos.append(swarm.positions.copy())
            frames_knows.append(swarm.knows_target.copy())

    return SimulationResult(
        params=params,
        circularity_error=c_err,
        informed_fraction=informed,
        initial_positions=initial,
        final_positions=swarm.positions.copy(),
        knows_target=swarm.knows_target.copy(),
        frame_iterations=np.array(frames_it) if record_every else None,
        frame_positions=np.array(frames_pos) if record_every else None,
        frame_knows=np.array(frames_knows) if record_every else None,
    )
