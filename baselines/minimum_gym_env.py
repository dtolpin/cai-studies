import gymnasium as gym
import numpy as np

class MinimalEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4} #

    def __init__(self):
        super().__init__()
        # Define minimal action and observation spaces
        self.action_space = gym.spaces.Discrete(2) # (e.g., Left or Right)
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32) # (e.g., a single float between 0 and 1)
        self._agent_location = 0
        self.render_mode = "human" # Or None, "rgb_array", etc.

    def reset(self, seed=None, options=None):
        super().reset(seed=seed) # Important for reproducibility
        # Reset agent to initial state (e.g., a random position)
        self._agent_location = self.observation_space.sample() 
        observation = np.array([self._agent_location], dtype=np.float32)
        info = {}
        return observation, info

    def step(self, action):
        # Update state based on action (logic for specific env goes here)
        if action == 0:
            self._agent_location -= 0.1
        elif action == 1:
            self._agent_location += 0.1
        
        # Ensure state stays within bounds
        self._agent_location = np.clip(self._agent_location, 0, 1)

        observation = np.array([self._agent_location], dtype=np.float32)
        reward = 1 if 0.45 < self._agent_location < 0.55 else 0 # Simple reward example
        terminated = bool(reward == 1) # Episode ends if goal reached
        truncated = False # Not using time limit here
        info = {}

        return observation, reward, terminated, truncated, info

    def render(self):
        # Implementation depends on the render mode (e.g., print to console, use Pygame)
        if self.render_mode == "human":
            print(f"Agent location: {self._agent_location}")

    def close(self):
        # Cleanup any resources (e.g., close Pygame windows)
        pass

