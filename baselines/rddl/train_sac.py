"""
train_sac.py - Train SAC on a single RDDL instance
"""

import os
import random
import time
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions.categorical import Categorical
import json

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

HD = 64

class DiscreteSACAgent(nn.Module):
    """SAC agent for discrete action spaces."""
    
    def __init__(self, env):
        super().__init__()
        obs_dim = np.prod(env.observation_space.shape)
        
        # Get number of actions
        import gymnasium as gym
        if isinstance(env.action_space, gym.spaces.Discrete):
            n_actions = env.action_space.n
        else:
            raise ValueError(f"Unsupported action space: {type(env.action_space)}")
        
        self.n_actions = n_actions
        
        # Actor network (policy)
        self.actor = MLP(obs_dim, n_actions, hidden_dims=[HD, HD])
        
        # Two Q-networks for clipped double Q-learning
        self.qf1 = MLP(obs_dim, n_actions, hidden_dims=[HD, HD])
        self.qf2 = MLP(obs_dim, n_actions, hidden_dims=[HD, HD])
        
        # Target Q-networks
        self.qf1_target = MLP(obs_dim, n_actions, hidden_dims=[HD, HD])
        self.qf2_target = MLP(obs_dim, n_actions, hidden_dims=[HD, HD])
        self.qf1_target.load_state_dict(self.qf1.state_dict())
        self.qf2_target.load_state_dict(self.qf2.state_dict())
    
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


def train_sac(
    domain_path: str,
    instance_path: str,
    total_timesteps: int = 100000,
    seed: int = 1,
    checkpoint_dir: str = "checkpoints",
    log_dir: str = "logs",
    alpha = 1,
    autotune = False
):
    """Train SAC on a single RDDL instance."""
    
    # Setup
    print("seed =", seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create environment
    env = RDDLWrapper(domain_path, instance_path)
    
    # Create experiment name
    domain_name = os.path.basename(os.path.dirname(instance_path))
    instance_name = os.path.basename(instance_path).replace('.rddl', '')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{domain_name}_{instance_name}_sac_{timestamp}"
    
    # Create directories
    exp_checkpoint_dir = os.path.join(checkpoint_dir, exp_name)
    exp_log_dir = os.path.join(log_dir, exp_name)
    os.makedirs(exp_checkpoint_dir, exist_ok=True)
    os.makedirs(exp_log_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Training SAC on {domain_name}/{instance_name}")
    print(f"{'='*60}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Device: {device}")
    print(f"Checkpoints: {exp_checkpoint_dir}")
    print(f"Logs: {exp_log_dir}")
    
    # Create agent
    agent = DiscreteSACAgent(env).to(device)
    
    # Optimizers
    q_optimizer = optim.Adam(
        list(agent.qf1.parameters()) + list(agent.qf2.parameters()),
        lr=3e-4
    )
    actor_optimizer = optim.Adam(agent.actor.parameters(), lr=3e-4)
    
    # Automatic entropy tuning
    if autotune:
        target_entropy = -0.98 * np.log(1 / env.action_space.n)
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha_optimizer = optim.Adam([log_alpha], lr=3e-4)
    else:
        log_alpha = torch.log(torch.tensor(alpha))
    
    # Replay buffer
    buffer_size = 100000
    rb_obs = np.zeros((buffer_size, *env.observation_space.shape), dtype=np.float32)
    rb_actions = np.zeros(buffer_size, dtype=np.int64)
    rb_rewards = np.zeros(buffer_size, dtype=np.float32)
    rb_next_obs = np.zeros((buffer_size, *env.observation_space.shape), dtype=np.float32)
    rb_dones = np.zeros(buffer_size, dtype=np.float32)
    rb_ptr = 0
    rb_size = 0
    
    # Training parameters
    batch_size = 256
    gamma = 1.0
    tau = 0.005
    learning_starts = 5000
    train_frequency = 1
    target_network_frequency = 1
    
    # Logging
    episode_rewards = []
    episode_lengths = []
    best_mean_reward = -np.inf
    
    # Training loop
    obs, _ = env.reset(seed=seed)
    episode_reward = 0
    episode_length = 0
    episode_count = 0
    
    start_time = time.time()
    
    for global_step in range(total_timesteps):
        # Sample action
        if global_step < learning_starts:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
                action = agent.get_action(obs_tensor).cpu().numpy()[0]
        
        # Execute action
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        episode_reward += reward
        episode_length += 1
        
        # Store transition
        rb_obs[rb_ptr] = obs
        rb_actions[rb_ptr] = action
        rb_rewards[rb_ptr] = reward
        rb_next_obs[rb_ptr] = next_obs
        rb_dones[rb_ptr] = float(done)
        
        rb_ptr = (rb_ptr + 1) % buffer_size
        rb_size = min(rb_size + 1, buffer_size)
        
        obs = next_obs
        
        if done:
            episode_count += 1
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            # Print progress
            mean_reward = np.mean(episode_rewards[-100:])
            print(f"Step {global_step}/{total_timesteps} | "
                  f"Episode {episode_count} | "
                  f"Reward: {episode_reward:.2f} | "
                  f"Length: {episode_length} | "
                  f"Mean(100): {mean_reward:.2f}")
            
            # Save checkpoint if best
            if mean_reward > best_mean_reward and episode_count >= 10:
                best_mean_reward = mean_reward
                checkpoint = {
                    'global_step': global_step,
                    'episode': episode_count,
                    'agent_state_dict': agent.state_dict(),
                    'mean_reward': mean_reward
                }
                checkpoint_path = os.path.join(exp_checkpoint_dir, "best_checkpoint.pt")
                torch.save(checkpoint, checkpoint_path)
                print(f"  → New best! Saved checkpoint (mean reward: {mean_reward:.2f})")
            
            obs, _ = env.reset()
            episode_reward = 0
            episode_length = 0
        
        # Training
        if global_step >= learning_starts and global_step % train_frequency == 0:
            # Sample batch
            indices = np.random.randint(0, rb_size, size=batch_size)
            b_obs = torch.FloatTensor(rb_obs[indices]).to(device)
            b_actions = torch.LongTensor(rb_actions[indices]).to(device)
            b_rewards = torch.FloatTensor(rb_rewards[indices]).to(device)
            b_next_obs = torch.FloatTensor(rb_next_obs[indices]).to(device)
            b_dones = torch.FloatTensor(rb_dones[indices]).to(device)

            # Update critics
            with torch.no_grad():
                next_logits = agent.actor(b_next_obs)
                next_probs = F.softmax(next_logits, dim=-1)
                next_log_probs = F.log_softmax(next_logits, dim=-1)
                
                qf1_next_target = agent.qf1_target(b_next_obs)
                qf2_next_target = agent.qf2_target(b_next_obs)
                min_qf_next_target = torch.min(qf1_next_target, qf2_next_target)
                
                next_q_value = (next_probs * (min_qf_next_target - log_alpha.exp() * next_log_probs)).sum(dim=-1)
                target_q = b_rewards + (1 - b_dones) * gamma * next_q_value
            
            qf1_values = agent.qf1(b_obs).gather(1, b_actions.unsqueeze(-1)).squeeze(-1)
            qf2_values = agent.qf2(b_obs).gather(1, b_actions.unsqueeze(-1)).squeeze(-1)
            
            qf1_loss = F.mse_loss(qf1_values, target_q)
            qf2_loss = F.mse_loss(qf2_values, target_q)
            qf_loss = qf1_loss + qf2_loss
            
            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()
            
            # Update actor
            logits = agent.actor(b_obs)
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            
            with torch.no_grad():
                qf1_values = agent.qf1(b_obs)
                qf2_values = agent.qf2(b_obs)
                min_qf_values = torch.min(qf1_values, qf2_values)
            
            actor_loss = (probs * (log_alpha.exp() * log_probs - min_qf_values)).sum(dim=-1).mean()
            
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()
            
            # Update alpha (recompute probs and log_probs to avoid graph reuse)
            if autotune:
                with torch.no_grad():
                    logits_alpha = agent.actor(b_obs)
                    probs_alpha = F.softmax(logits_alpha, dim=-1)
                    log_probs_alpha = F.log_softmax(logits_alpha, dim=-1)
                
                alpha_loss = -(log_alpha.exp() * (log_probs_alpha + target_entropy) * probs_alpha).sum(dim=-1).mean()
                
                alpha_optimizer.zero_grad()
                alpha_loss.backward()
                alpha_optimizer.step()
            
            # Update target networks
            if global_step % target_network_frequency == 0:
                for param, target_param in zip(agent.qf1.parameters(), agent.qf1_target.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
                for param, target_param in zip(agent.qf2.parameters(), agent.qf2_target.parameters()):
                    target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    
    env.close()
    
    # Save final checkpoint
    checkpoint = {
        'global_step': total_timesteps,
        'episode': episode_count,
        'agent_state_dict': agent.state_dict(),
        'mean_reward': np.mean(episode_rewards[-100:]) if episode_rewards else 0
    }
    final_checkpoint_path = os.path.join(exp_checkpoint_dir, "final_checkpoint.pt")
    torch.save(checkpoint, final_checkpoint_path)
    
    # Save training log
    log_data = {
        'domain': domain_name,
        'instance': instance_name,
        'algorithm': 'sac',
        'total_timesteps': total_timesteps,
        'seed': seed,
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'training_time': time.time() - start_time
    }
    
    log_path = os.path.join(exp_log_dir, "training_log.json")
    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Training completed!")
    print(f"Total episodes: {episode_count}")
    print(f"Best mean reward: {best_mean_reward:.2f}")
    print(f"Best checkpoint: {os.path.join(exp_checkpoint_dir, 'best_checkpoint.pt')}")
    print(f"Training log: {log_path}")
    print(f"{'='*60}\n")
    
    return agent, exp_checkpoint_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain-path", type=str, required=True)
    parser.add_argument("--instance-path", type=str, required=True)
    parser.add_argument("--total-timesteps", type=int, default=100000)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--seed", type=int, default=int(datetime.now().timestamp()))
    args = parser.parse_args()
    
    train_sac(
        domain_path=args.domain_path,
        instance_path=args.instance_path,
        total_timesteps=args.total_timesteps,
        seed=args.seed,
        alpha=args.alpha,
        autotune=args.autotune
    )
