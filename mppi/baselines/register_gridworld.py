"""
Register Grid World environments with Gymnasium.
Import this module before using the environments.
"""

import gymnasium as gym
from gridworld import GridWorldEnv


def register_gridworld_envs():
    """Register all Grid World environment variants."""

    gym.register(
        id="GridWorld-2-v0",
        entry_point="gridworld:GridWorldEnv",
        kwargs={
            "width": 4,
            "height": 4,
            "landscape": {5: [[3, 3]]},  # Goal
            "p_succ": 0.8,
            "r_scale": 1.0,
            "max_episode_steps": 20,
        },
    )

    gym.register(
        id="GridWorld-3-v0",
        entry_point="gridworld:GridWorldEnv",
        kwargs={
            "width": 4,
            "height": 4,
            "landscape": {
                3: [[1, 1], [2, 1], [1, 2], [2, 2]],  # Walls
                5: [[3, 3]],  # Goal
            },
            "p_succ": 0.8,
            "r_scale": 1.0,
            "max_episode_steps": 20,
        },
    )

    gym.register(
        id="GridWorld-4-v0",
        entry_point="gridworld:GridWorldEnv",
        kwargs={
            "width": 4,
            "height": 4,
            "landscape": {
                3: [
                    [0, 2],
                    [0, 3],
                    [1, 3],
                    [2, 0],
                    [3, 0],
                    [3, 1],
                ],  # Walls
                5: [[3, 3]],  # Goal
            },
            "p_succ": 0.8,
            "r_scale": 1.0,
            "max_episode_steps": 20,
        },
    )


def register_from_json(
    env_id: str, json_config: str, max_episode_steps: int = 20
):
    """
    Register a Grid World environment from JSON configuration.

    Args:
        env_id: Environment ID (e.g., 'GridWorld-Custom-v0')
        json_config: JSON string with grid configuration
        max_episode_steps: Maximum steps per episode
    """
    import json
    import numpy as np

    config = json.loads(json_config)

    # Reconstruct landscape from grid
    grid = np.array(config["Grid"])
    width, height = grid.shape
    landscape = {}

    for kind in range(6):  # PAVEMENT to GOAL
        locs = np.argwhere(grid == kind).tolist()
        if locs:
            landscape[kind] = locs

    gym.register(
        id=env_id,
        entry_point="gridworld:GridWorldEnv",
        kwargs={
            "width": width,
            "height": height,
            "landscape": landscape,
            "p_succ": config["PSucc"],
            "r_scale": config["RScale"],
            "max_episode_steps": max_episode_steps,
        },
    )


# Auto-register default environments when this module is imported
try:
    register_gridworld_envs()
    print("Grid World environments registered successfully!")
except gym.error.Error:
    # Already registered
    pass


if __name__ == "__main__":
    # Example: Register from JSON
    json_config = '{"Grid":[[0,0,0,0],[0,3,3,0],[0,3,3,0],[0,0,0,5]],"PSucc":0.9,"RScale":1,"S0":[-0.75,-0.75],"Xmin":-0.75,"Xmax":0.75,"Dx":0.5,"Ymin":-0.75,"Ymax":0.75,"Dy":0.5}'

    try:
        register_from_json(
            "GridWorld-FromJSON-v0", json_config, max_episode_steps=20
        )
        print("Custom environment registered from JSON!")
    except gym.error.Error:
        print("Environment already registered")

    # Test the environment
    env = gym.make("GridWorld-v0")
    obs, info = env.reset()
    print(f"Environment created successfully! Initial obs: {obs}")
    env.close()
