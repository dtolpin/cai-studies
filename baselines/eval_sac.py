"""
Evaluate a trained SAC policy and save trajectory returns to JSON.
"""
import json
import argparse
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from gridworld_gym import GridWorldEnv
from sac_gridworld import Actor


def evaluate_policy(
    model_path: str,
    env_id: str,
    n_episodes: int = 10000,
    seed: int = 0,
    deterministic: bool = True,
    device: str = "cuda",
    xmin = -1,
    dx = 1,
    ymin = -1,
    dy = 1,
):
    """
    Evaluate a trained SAC policy.
    
    Args:
        model_path: Path to saved model (.cleanrl_model file)
        env_id: Environment ID
        n_episodes: Number of episodes to evaluate
        seed: Random seed
        deterministic: If True, use greedy action selection (argmax)
        device: Device to run on
        
    Returns:
        List of episode returns
    """
    # Create environment
    env = gym.make(env_id)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    
    # Load the trained actor
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    
    # Create a dummy vectorized env just to get the shapes for Actor initialization
    class DummyVecEnv:
        def __init__(self, env):
            self.single_observation_space = env.observation_space
            self.single_action_space = env.action_space
    
    dummy_vec_env = DummyVecEnv(env)
    actor = Actor(dummy_vec_env).to(device)
    
    # Load saved weights
    saved_data = torch.load(model_path, map_location=device)
    actor.load_state_dict(saved_data[0])  # First element is actor state dict
    actor.eval()
    
    # Collect episode returns
    returns = []
    adict = {}
    vdict = {}
    imax = -1
    jmax = -1
    
    print(f"Evaluating policy for {n_episodes} episodes...")
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + episode)
        episode_return = 0.0
        done = False
        evdict = {}
        while True:
            # Get action from policy
            with torch.no_grad():
                obs_tensor = torch.Tensor(obs).unsqueeze(0).to(device)
                if deterministic:
                    # Greedy action selection
                    logits = actor(obs_tensor)
                    action = torch.argmax(logits, dim=1).cpu().numpy()[0]
                else:
                    # Stochastic action selection
                    action, _, _ = actor.get_action(obs_tensor)
                    action = action.cpu().numpy()[0]

            i = int(round((obs[0] - xmin)/dx))
            j = int(round((obs[1] - ymin)/dy))
            if i > imax:
                imax = i
            if j > jmax:
                jmax = j
            if i not in evdict:
                evdict[i] = {}
            if i not in vdict:
                vdict[i] = {}
                adict[i] = {}
            if j not in evdict[i]:
                evdict[i][j] = 0
            if j not in vdict[i]:
                vdict[i][j] = 0
                adict[i][j] = torch.softmax(
                    actor(obs_tensor), -1).detach().cpu().numpy()[0].tolist()
            evdict[i][j] = 1

            if done:
                break
            
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
            done = terminated or truncated

        for i in evdict.keys():
            for j in evdict[i].keys():
                vdict[i][j] += evdict[i][j]
        
        returns.append(float(episode_return))
        
        if (episode + 1) % 1000 == 0:
            print(f"Completed {episode + 1}/{n_episodes} episodes. "
                  f"Mean return (last 1000): {np.mean(returns[-1000:]):.2f}")
    
    env.close()

    visits = []
    actions = []
    assert imax==3 and jmax==3
    for i in range(imax + 1):
        visits.append([])
        actions.append([])
        for j in range(jmax + 1):
            if j in vdict[i]:
                visits[i].append(vdict[i][j])
                actions[i].append(adict[i][j])
            else:
                visits[i].append(0)
                actions[i].append([0.25, 0.25, 0.25, 0.25])

    return returns, visits, actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to saved model (.cleanrl_model file)")
    parser.add_argument("--env-id", type=str, default="GridWorld-v0",
                        help="Environment ID")
    parser.add_argument("--n-episodes", type=int, default=10000,
                        help="Number of episodes to evaluate")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use deterministic (greedy) action selection")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use (cuda or cpu)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file path")
    parser.add_argument("--xmin", type=float, default=-0.75)
    parser.add_argument("--dx", type=float, default=0.5)
    parser.add_argument("--ymin", type=float, default=-0.75)
    parser.add_argument("--dy", type=float, default=0.5)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"results_sac_{args.env_id}.json"
    
    # Run evaluation
    returns, visits, actions = evaluate_policy(
        model_path=args.model_path,
        env_id=args.env_id,
        n_episodes=args.n_episodes,
        seed=args.seed,
        deterministic=args.deterministic,
        device=args.device,
        xmin=args.xmin,
        dx=args.dx,
        ymin=args.ymin,
        dy=args.dy
    )
    
    # Compute statistics
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    min_return = np.min(returns)
    max_return = np.max(returns)
    
    print(f"\n{'='*50}")
    print(f"Evaluation Results ({args.n_episodes} episodes):")
    print(f"{'='*50}")
    print(f"Mean return: {mean_return:.4f} ± {std_return:.4f}")
    print(f"Min return:  {min_return:.4f}")
    print(f"Max return:  {max_return:.4f}")
    print(f"{'='*50}\n")
    
    # Save results to JSON
    results = {
        'returns': returns,
        'visits': visits,
        'actions': actions
    }

#   {
#        "model_path": args.model_path,
#        "env_id": args.env_id,
#        "n_episodes": args.n_episodes,
#        "seed": args.seed,
#        "deterministic": args.deterministic,
#        "returns": returns,
#        "statistics": {
#            "mean": float(mean_return),
#            "std": float(std_return),
#            "min": float(min_return),
#            "max": float(max_return)
#        }
#    }
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
