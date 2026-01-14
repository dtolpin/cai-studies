"""
eval_sac.py - Evaluate trained SAC agent on RDDL instance
"""

import os
import time
import json
import argparse
from datetime import datetime
import numpy as np
import torch

from utils import RDDLWrapper
from train_sac import DiscreteSACAgent


def evaluate_sac(
    domain_path: str,
    instance_path: str,
    checkpoint_path: str,
    n_episodes: int = 10,
    seed: int = 42,
    deterministic: bool = False,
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
    
    # Create agent with same structure as training
    agent = DiscreteSACAgent(env).to(device)
    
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
    parser.add_argument("--seed", type=int, default=int(time.time()))
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--output-dir", type=str, default="eval_results")
    args = parser.parse_args()
    
    evaluate_sac(
        domain_path=args.domain_path,
        instance_path=args.instance_path,
        checkpoint_path=args.checkpoint,
        n_episodes=args.n_episodes,
        seed=args.seed,
        deterministic=args.deterministic,
        output_dir=args.output_dir
    )
