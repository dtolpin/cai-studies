import gymnasium as gym
from gymnasium import spaces
import numpy as np
import json

PROB_PASS_NO_PREREQ = 0.8
PROB_PASS = 0.2

COST_TAKE_COURSE = -1.0
COST_RETAKE_COURSE = -2.0
PENALTY_INCOMPLETE = -5.0


def _make_actions(ncourses, max_actions):
    """Builds a list of actions."""
    kactions = [[]]
    actions = []
    for _ in range(max_actions):
        kactions_ = []
        for action in kactions:
            for ic in range(ncourses):
                if ic in action:
                    break
                action_ = action.copy()
                action_.append(ic)
                kactions_.append(action_)
                actions.append(action_)
        kactions = kactions_

    return actions


class AcademicAdvisingEnv(gym.Env):
    """Grid World environment with Gymnasium interface."""

    metadata = {"render_modes": None}

    def __init__(
        self,
        courses,
        prerequisites,
        requirements,
        max_nondef_actions,
        horizon,
    ):
        super().__init__()
        self.ncourses = len(courses)
        self.actions = _make_actions(
            self.ncourses, max_nondef_actions
        )
        self.prereqs = [
            prerequisites.get(ic, []) for ic in range(self.ncourses)
        ]
        self.requirs = requirements
        self.horizon = horizon

        self.s0 = np.zeros(2 * self.ncourses, dtype=np.float32)

        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(2 * self.ncourses,),
            dtype=np.float32,
        )

        self.state = None

    def is_complete(self, state):
        """whether the academic program is complete"""
        for ic in self.requirs:
            if state[2 * ic + 1] != 1.0:
                return False
        return True

    def step(self, action):
        """Execute one step in the environment."""
        if self.state is None:
            raise RuntimeError(
                "Environment not reset. "
                "Call reset() before step()."
            )
        self.cur_step += 1

        reward = 0.0
        for ic in self.actions[action]:
            if self.state[2 * ic] == 1.0:
                reward += COST_RETAKE_COURSE
            else:
                reward += COST_TAKE_COURSE

            self.state[2 * ic] = 1.0
            if len(self.prereqs[ic]) == 0:
                p_pass = PROB_PASS_NO_PREREQ
            else:
                p_pass = PROB_PASS
                npassed = 0
                for jc in self.prereqs[ic]:
                    if self.state[2 * jc + 1] == 1.0:
                        npassed += 1
                p_pass += (
                    (1 - p_pass)
                    * npassed
                    / (len(self.prereqs[ic]) + 1)
                )
            if np.random.random() < p_pass:
                self.state[2 * ic + 1] = 1.0

        terminated = self.is_complete(self.state)
        if not terminated:
            reward += PENALTY_INCOMPLETE
        truncated = self.cur_step >= self.horizon

        return self.state, reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        """Reset the environment."""
        super().reset(seed=seed)
        self.state = self.s0.copy()
        self.cur_step = 0
        return self.state, {}
