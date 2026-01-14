"""
eval_sac.py - Evaluate trained SAC agent on RDDL instance
"""

import os
import json
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

from utils import RDDLWrapper


class MLP(nn.Module):
    """Simple MLP network."""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dims=[256, 256]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class DiscreteSACAgent(nn.Module):
    """SAC agent for discrete action spaces."""
    
    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.actor = MLP(obs_dim, n_actions, hidden_dims=[256, 256])
        self.qf1 = MLP(obs_dim, n_actions, hidden_dims=[256, 256])
        self.qf2 = MLP(obs_dim, n_actions, hidden_dims=[256, 256])
        self.n_actions = n_actions
    
    def get_action(self, obs, deterministic=False):
        """Sample action from policy."""
        logits = self.actor(obs)
        probs = F.softmax(logits, dim=-1)
        
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            dist = Categorical(probs)
            action = dist.sample()
        
        return action


def evaluate_sac(
    domain_path: str,
    instance_path: str,
    checkpoint_path: str,
    n_episodes: int = 10,
    seed: int = 42,
    deterministic: bool = True,
    output_dir: str = "eval_results"
):
    """Evaluate SAC agent on a single RDDL instance."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create environment
    env = RDDLWrapper(domain_path, instance_path)
    
    # Get names
    domain_name = os.path.basename(os.path.dirname(instance_path))
    instance_name = os.path.basename(instance_path).replace('.rddl', '')
    
    print(f"\n{'='*60}")
    print(f"Evaluating SAC on {domain_name}/{instance_name}")
    print(f"{'='*60}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Episodes: {n_episodes}")
    print(f"Deterministic: {deterministic}")
    print(f"Device: {device}")
    
    # Load agent
    obs_dim = np.prod(env.observation_space.shape)
    n_actions = env.action_space.n
    agent = DiscreteSACAgent(obs_dim, n_actions).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    agent.load_state_dict(checkpoint['agent_state_dict'])
    agent.eval()
    
    print(f"Loaded checkpoint from step {checkpoint.get('global_step', 'unknown')}")
    
    # Run evaluation episodes
    episode_returns = []
    episode_lengths = []
    
    print(f"\nRunning {n_episodes} evaluation episodes...")
    
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        episode_return = 0.0
        episode_length = 0
        
        while True:
            # Get action
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
                action = agent.get_action(obs_tensor, deterministic=deterministic)
                action = action.cpu().numpy()[0]
            
            # Step
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            episode_length += 1
            
            if terminated or truncated:
                break
        
        episode_returns.append(float(episode_return))
        episode_lengths.append(episode_length)
        
        print(f"  Episode {i+1}/{n_episodes}: Return={episode_return:.2f}, Length={episode_length}")
    
    env.close()
    
    # Compute statistics
    returns_array = np.array(episode_returns)
    mean_return = float(np.mean(returns_array))
    std_return = float(np.std(returns_array))
    min_return = float(np.min(returns_array))
    max_return = float(np.max(returns_array))
    
    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"Mean Return: {mean_return:.2f} ± {std_return:.2f}")
    print(f"Min/Max: {min_return:.2f} / {max_return:.2f}")
    print(f"Mean Length: {np.mean(episode_lengths):.1f}")
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Detailed results
    results = {
        "algorithm": "sac",
        "domain": domain_name,
        "instance": instance_name,
        "checkpoint": checkpoint_path,
        "timestamp": timestamp,
        "n_episodes": n_episodes,
        "deterministic": deterministic,
        "seed": seed,
        "episode_returns": episode_returns,
        "episode_lengths": episode_lengths,
        "statistics": {
            "mean_return": mean_return,
            "std_return": std_return,
            "min_return": min_return,
            "max_return": max_return,
            "mean_length": float(np.mean(episode_lengths))
        }
    }
    
    filename = f"{domain_name}_{instance_name}_sac_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {filepath}")
    print(f"{'='*60}\n")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain-path", type=str, required=True)
    parser.add_argument("--instance-path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--output-dir", type=str, default="eval_results")
    args = parser.parse_args()
    
    evaluate_sac(
        domain_path=args.domain_path,
        instance_path=args.instance_path,
        checkpoint_path=args.checkpoint,
        n_episodes=args.n_episodes,
        seed=args.seed,
        deterministic=not args.stochastic,
        output_dir=args.output_dir
    )
