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

R_BUMP = 0


class GridWorldEnv(gym.Env):
    """Grid World environment with Gymnasium interface."""
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        width: int = 4,
        height: int = 4,
        landscape: Optional[Dict[int, list]] = None,
        p_succ: float = 0.9,
        r_scale: float = 1.0,
        max_episode_steps: int = 20,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        
        self.width = width
        self.height = height
        self.p_succ = p_succ
        self.r_scale = r_scale
        self.max_episode_steps = max_episode_steps
        self.current_step = 0
        self.render_mode = render_mode
        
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
        
    @classmethod
    def from_json(cls, json_str: str, max_episode_steps: int = 20, render_mode: Optional[str] = None):
        """Create environment from JSON configuration."""
        config = json.loads(json_str)
        
        # Reconstruct landscape from grid
        grid = np.array(config["Grid"])
        width, height = grid.shape
        landscape = {}
        
        for kind in range(6):  # PAVEMENT to GOAL
            locs = np.argwhere(grid == kind).tolist()
            if locs:
                landscape[kind] = locs
        
        return cls(
            width=width,
            height=height,
            landscape=landscape,
            p_succ=config["PSucc"],
            r_scale=config["RScale"],
            max_episode_steps=max_episode_steps,
            render_mode=render_mode,
        )
    
    def state_to_loc(self, state: np.ndarray) -> Tuple[int, int]:
        """Convert continuous state to grid location."""
        i = int(np.round((state[0] - self.xmin) / self.dx))
        j = int(np.round((state[1] - self.ymin) / self.dy))
        return i, j
    
    def loc_to_state(self, i: int, j: int) -> np.ndarray:
        """Convert grid location to continuous state."""
        x = self.xmin + i * self.dx
        y = self.ymin + j * self.dy
        return np.array([x, y], dtype=np.float32)
    
    def compute_reward(
        self, state: np.ndarray, action: int, next_state: np.ndarray
    ) -> float:
        """Compute reward for transition."""
        i, j = self.state_to_loc(state)
        
        # No reward in absorbing states
        if self.grid[i, j] in [GOAL, SWAMP]:
            return 0.0
        
        i_next, j_next = self.state_to_loc(next_state)
        r = R_ACTION[action] + R_CELL[self.grid[i_next, j_next]]
        if i==i_next and j==j_next:
            r += R_BUMP
        return r * self.r_scale
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        if self.state is None:
            raise RuntimeError("Environment not reset. Call reset() before step().")
        
        self.current_step += 1
        
        # Store current state for reward computation
        current_state = self.state.copy()
        i, j = self.state_to_loc(current_state)
        
        # Check if in absorbing state
        if self.grid[i, j] in [GOAL, SWAMP]:
            # Stay in place
            terminated = True
            truncated = self.current_step >= self.max_episode_steps
            reward = 0.0
            return self.state.copy(), reward, terminated, truncated, {}
        
        # Determine actual action (with stochasticity)
        actual_action = action
        if np.random.random() > self.p_succ:
            # Action fails, go perpendicular
            if np.random.random() > 0.5:
                # Rotate clockwise
                actual_action = (action + 1) % N_ACTIONS
            else:
                # Rotate counter-clockwise
                actual_action = (action - 1) % N_ACTIONS
        
        # Execute action
        x, y = self.state
        
        if actual_action == RIGHT:
            x += self.dx
        elif actual_action == UP:
            y += self.dy
        elif actual_action == LEFT:
            x -= self.dx
        elif actual_action == DOWN:
            y -= self.dy
        
        # Clip to bounds
        x = np.clip(x, self.xmin, self.xmax)
        y = np.clip(y, self.ymin, self.ymax)
        
        self.state = np.array([x, y], dtype=np.float32)
        
        # Compute reward
        reward = self.compute_reward(current_state, action, self.state)
        
        # Check if reached goal or swamp
        i_next, j_next = self.state_to_loc(self.state)
        terminated = self.grid[i_next, j_next] in [GOAL, SWAMP]
        
        # Check if max steps reached
        truncated = self.current_step >= self.max_episode_steps
        
        return self.state.copy(), reward, terminated, truncated, {}
    
    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        super().reset(seed=seed)
        self.state = self.s0.copy()
        self.current_step = 0
        return self.state.copy(), {}
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            self._render_text()
    
    def _render_text(self):
        """Simple text rendering."""
        symbols = {
            PAVEMENT: '.',
            MEADOW: 'M',
            DIRT: 'D',
            WALL: '#',
            SWAMP: 'S',
            GOAL: 'G',
        }
        
        if self.state is None:
            print("Environment not initialized")
            return
        
        agent_i, agent_j = self.state_to_loc(self.state)
        
        print("\n" + "="*self.width*2)
        for j in range(self.height-1, -1, -1):
            row = ""
            for i in range(self.width):
                if i == agent_i and j == agent_j:
                    row += "A "
                else:
                    row += symbols[self.grid[i, j]] + " "
            print(row)
        print("="*self.width*2)


# Example usage and testing
if __name__ == "__main__":
    # Create environment from JSON
    json_config = '{"Grid":[[0,0,0,0],[0,3,3,0],[0,3,3,0],[0,0,0,5]],"PSucc":0.9,"RScale":1,"S0":[-0.75,-0.75],"Xmin":-0.75,"Xmax":0.75,"Dx":0.5,"Ymin":-0.75,"Ymax":0.75,"Dy":0.5}'
    
    env = GridWorldEnv.from_json(json_config, render_mode="human")
    
    # Test the environment
    obs, info = env.reset(seed=42)
    print(f"Initial observation: {obs}")
    env.render()
    
    # Take a few random steps
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"\nStep {i+1}: Action={action}, Reward={reward:.2f}, Terminated={terminated}")
        env.render()
        
        if terminated or truncated:
            print("Episode finished!")
            break
    
    env.close()
