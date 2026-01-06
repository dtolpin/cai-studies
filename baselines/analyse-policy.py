"""
Analyze learned SAC policy behavior in detail.
"""
import numpy as np
import torch
import gymnasium as gym
import register_gridworld
from sac_gridworld import Actor
import argparse


def analyze_policy_at_state(actor, env, state, device):
    """Analyze policy distribution at a specific state."""
    with torch.no_grad():
        obs_tensor = torch.Tensor(state).unsqueeze(0).to(device)
        logits = actor(obs_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    
    action_names = ['Right', 'Up', 'Left', 'Down']
    return {action_names[i]: probs[i] for i in range(4)}


def analyze_policy_spatial(model_path, env_id='GridWorld-v0', device='cuda'):
    """Analyze policy across all grid locations."""
    
    # Load model
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    env = gym.make(env_id)
    
    class DummyVecEnv:
        def __init__(self, env):
            self.single_observation_space = env.observation_space
            self.single_action_space = env.action_space
    
    dummy_vec_env = DummyVecEnv(env)
    actor = Actor(dummy_vec_env).to(device)
    saved_data = torch.load(model_path, map_location=device)
    actor.load_state_dict(saved_data[0])
    actor.eval()
    
    # Analyze policy at each grid location
    print("=" * 80)
    print("POLICY ANALYSIS BY GRID LOCATION")
    print("=" * 80)
    
    from gridworld_gym import WALL, GOAL
    
    for j in range(env.unwrapped.height - 1, -1, -1):
        print(f"\nRow {j}:")
        for i in range(env.unwrapped.width):
            cell_type = env.unwrapped.grid[i, j]
            state = env.unwrapped.loc_to_state(i, j)
            
            if cell_type == GOAL:
                print(f"  ({i},{j}) [GOAL]: N/A")
            else:
                policy = analyze_policy_at_state(actor, env, state, device)
                max_action = max(policy, key=policy.get)
                max_prob = policy[max_action]
                
                print(f"  ({i},{j}): {max_action:5s} ({max_prob:.2f}) | " + 
                      " ".join([f"{k[0]}:{v:.2f}" for k, v in policy.items()]))
    
    env.close()


def test_from_start(model_path, env_id='GridWorld-v0', n_episodes=100, device='cuda'):
    """Test policy starting from initial state."""
    
    # Load model
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    env = gym.make(env_id)
    
    class DummyVecEnv:
        def __init__(self, env):
            self.single_observation_space = env.observation_space
            self.single_action_space = env.action_space
    
    dummy_vec_env = DummyVecEnv(env)
    actor = Actor(dummy_vec_env).to(device)
    saved_data = torch.load(model_path, map_location=device)
    actor.load_state_dict(saved_data[0])
    actor.eval()
    
    print("\n" + "=" * 80)
    print(f"TESTING FROM START STATE ({n_episodes} episodes)")
    print("=" * 80)
    
    returns = []
    reached_goal = 0
    hit_walls = 0
    action_counts = np.zeros(4)
    
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        episode_return = 0
        episode_hit_wall = False
        done = False
        
        while not done:
            with torch.no_grad():
                obs_tensor = torch.Tensor(obs).unsqueeze(0).to(device)
                action, _, _ = actor.get_action(obs_tensor)
                action = action.cpu().numpy()[0]
            
            action_counts[action] += 1
            
            next_obs, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
            
            # Check if hit wall (reward = -1.1)
            if reward < -0.5:
                episode_hit_wall = True
            
            obs = next_obs
            done = terminated or truncated
            
            # Check if reached goal
            if terminated:
                loc = env.unwrapped.state_to_loc(obs)
                if env.unwrapped.grid[loc[0], loc[1]] == 5:  # GOAL
                    reached_goal += 1
        
        returns.append(episode_return)
        if episode_hit_wall:
            hit_walls += 1
    
    print(f"\nResults:")
    print(f"  Mean return: {np.mean(returns):.2f} ± {np.std(returns):.2f}")
    print(f"  Min return: {np.min(returns):.2f}")
    print(f"  Max return: {np.max(returns):.2f}")
    print(f"  Reached goal: {reached_goal}/{n_episodes} ({100*reached_goal/n_episodes:.1f}%)")
    print(f"  Hit walls: {hit_walls}/{n_episodes} ({100*hit_walls/n_episodes:.1f}%)")
    
    action_names = ['Right', 'Up', 'Left', 'Down']
    action_probs = action_counts / action_counts.sum()
    print(f"\nAction distribution:")
    for i, name in enumerate(action_names):
        print(f"  {name:5s}: {action_probs[i]:.3f}")
    
    env.close()
    return returns


def compare_with_random(env_id='GridWorld-v0', n_episodes=100):
    """Compare with random policy baseline."""
    
    print("\n" + "=" * 80)
    print(f"RANDOM POLICY BASELINE ({n_episodes} episodes)")
    print("=" * 80)
    
    env = gym.make(env_id)
    returns = []
    reached_goal = 0
    
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        episode_return = 0
        done = False
        
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
            done = terminated or truncated
            
            if terminated:
                loc = env.unwrapped.state_to_loc(obs)
                if env.unwrapped.grid[loc[0], loc[1]] == 5:  # GOAL
                    reached_goal += 1
        
        returns.append(episode_return)
    
    print(f"\nResults:")
    print(f"  Mean return: {np.mean(returns):.2f} ± {np.std(returns):.2f}")
    print(f"  Min return: {np.min(returns):.2f}")
    print(f"  Max return: {np.max(returns):.2f}")
    print(f"  Reached goal: {reached_goal}/{n_episodes} ({100*reached_goal/n_episodes:.1f}%)")
    
    env.close()
    return returns


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--env-id", type=str, default="GridWorld-v0")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-episodes", type=int, default=100)
    args = parser.parse_args()
    
    # Analyze spatial policy
    analyze_policy_spatial(args.model_path, args.env_id, args.device)
    
    # Test from start
    sac_returns = test_from_start(args.model_path, args.env_id, args.n_episodes, args.device)
    
    # Compare with random
    random_returns = compare_with_random(args.env_id, args.n_episodes)
    
    # Statistical comparison
    print("\n" + "=" * 80)
    print("COMPARISON")
    print("=" * 80)
    print(f"SAC mean: {np.mean(sac_returns):.2f}")
    print(f"Random mean: {np.mean(random_returns):.2f}")
    print(f"Improvement: {np.mean(sac_returns) - np.mean(random_returns):.2f}")
