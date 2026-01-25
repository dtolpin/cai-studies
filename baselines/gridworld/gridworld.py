import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any
import json

# Cell kinds
PAVEMENT = 0
MEADOW = 1
DIRT = 2
WALL = 3
SWAMP = 4
GOAL = 5

# Actions
RIGHT = 0
UP = 1
LEFT = 2
DOWN = 3
N_ACTIONS = 4

# Rewards
R_CELL = {
    PAVEMENT: 0.0,
    MEADOW: 0.5,
    DIRT: -0.5,
    WALL: -1.0,
    SWAMP: -5.0,
    GOAL: 5.0,
}

R_ACTION = {
    RIGHT: -0.1,
    UP: -0.1,
    LEFT: -0.1,
    DOWN: -0.1,
}

class GridWorldEnv(gym.Env):
    """Grid World environment with Gymnasium interface."""
    
    metadata = {"render_modes": None}
    
    def __init__(
        self,
        width: int,
        height: int,
        landscape: Optional[Dict[int, list]],
        p_succ: float,
        r_scale: float,
        max_episode_steps: int,
    ):
        super().__init__()
        
        self.width = width
        self.height = height
        self.p_succ = p_succ
        self.r_scale = r_scale
        self.max_episode_steps = max_episode_steps
        self.step = 0
        
        # Initialize grid
        self.grid = np.zeros((width, height), dtype=np.int32)
        
        # Populate landscape
        if landscape is not None:
            for kind, locations in landscape.items():
                for loc in locations:
                    self.grid[loc[0], loc[1]] = kind
        
        # Compute coordinate system
        self.dx = 2.0 / width
        self.dy = 2.0 / height
        self.xmin = -1.0 + self.dx / 2.0
        self.ymin = -1.0 + self.dy / 2.0
        self.xmax = self.xmin + (width - 1) * self.dx
        self.ymax = self.ymin + (height - 1) * self.dy
        
        # Initial state (bottom-left corner)
        self.s0 = np.array([self.xmin, self.ymin], dtype=np.float32)
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(
            low=np.array([self.xmin, self.ymin], dtype=np.float32),
            high=np.array([self.xmax, self.ymax], dtype=np.float32),
            shape=(2,),
            dtype=np.float32
        )
        
        # Current state
        self.state = None
        
    def state_to_loc(self, state: np.ndarray) -> Tuple[int, int]:
        """Convert continuous state to grid location."""
        i = int(np.round((state[0] - self.xmin) / self.dx))
        j = int(np.round((state[1] - self.ymin) / self.dy))
        return i, j
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        if self.state is None:
            raise RuntimeError("Environment not reset. Call reset() before step().")
        self.step += 1
        i, j = self.state_to_loc(self.state)

        # Check if in absorbing state
        if self.grid[i, j] in [GOAL, SWAMP]:
            # Stay in place
            reward = 0.0
		else:
			# Determine actual action (with stochasticity)
			actual_action = action
			if np.random.random() > self.p_succ:
				# Action fails, go perpendicular
				if np.random.random() > 0.5:
					match action:
						case RIGHT:
							actual_action = UP
						case UP:
							actual_action = LEFT
						case LEFT:
							actual_action = DOWN
						case DOWN:
							action_action = RIGHT
				else:
					match action:
						case RIGHT:
							actual_action = DOWN
						case UP:
							actual_action = RIGHT
						case LEFT:
							actual_action = UP
						case DOWN:
							actual_action = LEFT
			
			# Execute action
			x, y = self.state
			match actual_action:
				case RIGHT:
					x += self.dx
				case UP:
					y += self.dy
				case LEFT:
					x -= self.dx
				case DOWN:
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
		truncated = self.step >= self.max_episode_steps
			
        return self.state, reward, False, truncated, {}
    
    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        super().reset(seed=seed)
        self.state = self.s0
        self.step = 0
        return self.state, {}
