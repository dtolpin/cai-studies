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
    """Builds a list of actions.
    """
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

    metadata = {"render_modes"}

    def __init__(
        self,
        courses,
        prerequisites,
        requirements,
        max_nondef_actions,
        horizon
    ):
        super().__init__()
        self.ncourses = len(courses)
        self.actions = _make_actions(self.ncourses, max_nondef_actions)
        self.prereqs = [prerequisites.get(ic, [])
                        for ic in range(self.ncourses)]
        self.requirs = requiremens

        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Box(
            low=0.0, high=0.0,
            shape=(2 * self.ncourses, )
            dtype=np.float32)

    def is_complete(self, state):
        for ic in self.requirs:
            if state[2 * ic + 1] != 1.0:
                return False
        return True

    def state_to_loc(self, state):
        """Convert continuous state to grid location."""
        i = int(np.round((state[0] - self.xmin) / self.dx))
        j = int(np.round((state[1] - self.ymin) / self.dy))
        return i, j

    def step(self, action):
        """Execute one step in the environment."""
        if self.state is None:
            raise RuntimeError("Environment not reset. "
                               "Call reset() before step().")
        self.cur_step += 1
        i, j = self.state_to_loc(self.state)

        # Check if in absorbing state
        if self.grid[i, j] in [Cell.GOAL, Cell.SWAMP]:
            # Stay in place
            reward = 0.0
        else:
            # Determine actual action (with stochasticity)
            actual_action = action
            if np.random.random() > self.p_succ:
                # Action fails, go perpendicular
                if np.random.random() > 0.5:
                    match action:
                        case Action.RIGHT:
                            actual_action = Action.UP
                        case Action.UP:
                            actual_action = Action.LEFT
                        case Action.LEFT:
                            actual_action = Action.DOWN
                        case Action.DOWN:
                            action_action = Action.RIGHT
                else:
                    match action:
                        case Action.RIGHT:
                            actual_action = Action.DOWN
                        case Action.UP:
                            actual_action = Action.RIGHT
                        case Action.LEFT:
                            actual_action = Action.UP
                        case Action.DOWN:
                            actual_action = Action.LEFT

            # Execute action
            x, y = self.state
            match actual_action:
                case Action.RIGHT:
                    x += self.dx
                case Action.UP:
                    y += self.dy
                case Action.LEFT:
                    x -= self.dx
                case Action.DOWN:
                    y -= self.dy

            # Clip to bounds
            x = np.clip(x, self.xmin, self.xmax)
            y = np.clip(y, self.ymin, self.ymax)
            self.state = np.array([x, y], dtype=np.float32)

            # Reward
            i_next, j_next = self.state_to_loc(self.state)
            r = R_ACTION[action] + R_CELL[self.grid[i_next, j_next]]
            reward = r * self.r_scale

        # Check if max steps reached
        truncated = self.cur_step >= self.max_episode_steps

        return self.state, reward, False, truncated, {}

    def reset(self, seed = None, options = None):
        """Reset the environment."""
        super().reset(seed=seed)
        self.state = self.s0
        self.cur_step = 0
        return self.state, {}
