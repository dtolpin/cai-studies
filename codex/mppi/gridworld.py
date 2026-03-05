from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np


Action = int
State = int
Coord = Tuple[int, int]

RIGHT = 0
UP = 1
LEFT = 2
DOWN = 3
NUM_ACTIONS = 4


@dataclass(frozen=True)
class GridWorldSpec:
    n_rows: int
    n_cols: int
    start: Coord
    p_succ: float = 0.8
    horizon: int = 20
    red_cells: Tuple[Coord, ...] = ()
    swamp_cells: Tuple[Coord, ...] = ()
    goal_cells: Tuple[Coord, ...] = ()
    pavement_reward: float = 0.0
    action_cost: float = -0.1
    red_reward: float = -1.0
    swamp_reward: float = -5.0
    goal_reward: float = 5.0


class GridWorld:
    """Slippery grid world used in the paper's case studies."""

    def __init__(self, spec: GridWorldSpec):
        self.spec = spec
        self.num_states = spec.n_rows * spec.n_cols
        self.num_actions = NUM_ACTIONS
        self._reward_by_state = [spec.pavement_reward for _ in range(self.num_states)]

        self._goal_states = {self.coord_to_state(c) for c in spec.goal_cells}
        self._swamp_states = {self.coord_to_state(c) for c in spec.swamp_cells}
        self._red_states = {self.coord_to_state(c) for c in spec.red_cells}
        self._absorbing = self._goal_states | self._swamp_states

        for s in self._red_states:
            self._reward_by_state[s] = spec.red_reward
        for s in self._goal_states:
            self._reward_by_state[s] = spec.goal_reward
        for s in self._swamp_states:
            self._reward_by_state[s] = spec.swamp_reward

        self.start_state = self.coord_to_state(spec.start)

    def coord_to_state(self, coord: Coord) -> State:
        r, c = coord
        return r * self.spec.n_cols + c

    def state_to_coord(self, s: State) -> Coord:
        return (s // self.spec.n_cols, s % self.spec.n_cols)

    def is_absorbing(self, s: State) -> bool:
        return s in self._absorbing

    def reward_of(self, s: State) -> float:
        return float(self._reward_by_state[s])

    def transition_reward(self, s: State, action: Action, s_next: State) -> float:
        if self.is_absorbing(s):
            return 0.0
        return float(self.spec.action_cost + self.reward_of(s_next))

    def _adjacent_dirs(self, action: Action) -> Tuple[Action, Action]:
        if action in (RIGHT, LEFT):
            return (UP, DOWN)
        return (RIGHT, LEFT)

    def _move(self, s: State, action: Action) -> State:
        r, c = self.state_to_coord(s)
        if action == RIGHT:
            c = min(c + 1, self.spec.n_cols - 1)
        elif action == LEFT:
            c = max(c - 1, 0)
        elif action == UP:
            r = max(r - 1, 0)
        elif action == DOWN:
            r = min(r + 1, self.spec.n_rows - 1)
        return self.coord_to_state((r, c))

    def sample_next_state(self, key: jax.Array, s: State, action: Action) -> State:
        if self.is_absorbing(s):
            return s

        key_u, key_v = jax.random.split(key)
        u = float(jax.random.uniform(key_u))
        v = float(jax.random.uniform(key_v))
        return self.sample_next_state_uv(s, action, u, v)

    def sample_next_state_uv(self, s: State, action: Action, u: float, v: float) -> State:
        """Transition sampler from explicit uniforms."""
        if self.is_absorbing(s):
            return s

        if u > self.spec.p_succ:
            if v > 0.5:
                if action == RIGHT:
                    action = UP
                elif action == UP:
                    action = LEFT
                elif action == LEFT:
                    action = DOWN
                elif action == DOWN:
                    action = RIGHT
            else:
                if action == RIGHT:
                    action = DOWN
                elif action == UP:
                    action = RIGHT
                elif action == LEFT:
                    action = UP
                elif action == DOWN:
                    action = LEFT
        return self._move(s, action)

    def step_np(self, rng: np.random.Generator, s: State, action: Action) -> Tuple[State, float]:
        """NumPy RNG step for faster Python-loop simulation paths."""
        if self.is_absorbing(s):
            return s, 0.0
        s_next = self.sample_next_state_uv(s, action, float(rng.random()), float(rng.random()))
        return s_next, self.transition_reward(s, action, s_next)

    def step(self, key: jax.Array, s: State, action: Action) -> Tuple[State, float]:
        if self.is_absorbing(s):
            return s, 0.0
        s_next = self.sample_next_state(key, s, action)
        return s_next, self.transition_reward(s, action, s_next)

    def cell_type_index(self, s: State) -> int:
        if s in self._goal_states:
            return 2
        if s in self._swamp_states:
            return 3
        if s in self._red_states:
            return 1
        return 0

    def state_features(self, s: State) -> jax.Array:
        r, c = self.state_to_coord(s)
        # Coordinate parameterization:
        # x/y are cell-center coordinates in [-1, 1], with y increasing upward.
        dx = 2.0 / float(self.spec.n_cols)
        dy = 2.0 / float(self.spec.n_rows)
        x = -1.0 + dx * (c + 0.5)
        y = -1.0 + dy * ((self.spec.n_rows - 1 - r) + 0.5)
        return jnp.array([x, y], dtype=jnp.float32)

    def all_state_features(self) -> jax.Array:
        return jnp.stack([self.state_features(s) for s in range(self.num_states)], axis=0)

    def action_name(self, action: Action) -> str:
        return ("R", "U", "L", "D")[action]
