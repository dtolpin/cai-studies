import gymnasium as gym
import register_gridworld
import numpy as np

env = gym.make('GridWorld-v0')
returns = []
for _ in range(1000):
    obs, _ = env.reset()
    ret = 0
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        ret += reward
        done = terminated or truncated
    returns.append(ret)

print(f"Random policy mean return: {np.mean(returns):.2f}")
