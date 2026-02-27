# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/sac/#sac_ataripy
# Modified for low-dimensional state spaces (Grid World domain)
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

# Register Grid World environments
import register_gridworld

# Register Academic Advising environments
import register_advising

# Register BlackJack environments
import register_blackjack

# Register Triangle Tireworld
import register_tireworld


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = int.from_bytes(os.urandom(4), byteorder="big")
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Early stopping arguments
    early_stopping: bool = False
    """whether to use early stopping based on mean episode return"""
    early_stopping_threshold: float = 4.0
    """mean return threshold for early stopping"""
    early_stopping_patience: int = 10
    """number of evaluations below threshold before stopping"""

    # Algorithm specific arguments
    env_id: str = "GridWorld-3-v0"
    """the id of the environment"""
    total_timesteps: int = 100000
    """total timesteps of the experiments"""
    buffer_size: int = 100000
    """the replay memory buffer size"""
    gamma: float = 1.00
    """the discount factor gamma (1.0 = no discounting)"""
    tau: float = 1.0
    """target smoothing coefficient"""
    batch_size: int = 64
    """the batch size of sample from the replay memory"""
    learning_starts: int = 2000
    """timestep to start learning"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 3e-4
    """the learning rate of the Q network optimizer"""
    update_frequency: int = 4
    """the frequency of training updates"""
    target_network_frequency: int = 8000
    """the frequency of updates for the target networks"""
    alpha: float = 1.0
    """Entropy regularization coefficient."""
    autotune: bool = False
    """automatic tuning of the entropy coefficient"""


def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        return env

    return thunk


# ALGO LOGIC: initialize agent here:
# NOTE: Separate Actor and Critics - not sharing encoder
QW = 64
AW = 64


class QNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(
            np.array(env.single_observation_space.shape).prod(), QW
        )
        self.fc2 = nn.Linear(QW, QW)
        self.fc3 = nn.Linear(QW, env.single_action_space.n)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class Actor(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(
            np.array(env.single_observation_space.shape).prod(), AW
        )
        self.fc2 = nn.Linear(AW, AW)
        self.fc3 = nn.Linear(AW, env.single_action_space.n)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def get_action(self, x):
        logits = self(x)
        policy_dist = Categorical(logits=logits)
        action = policy_dist.sample()
        # Action probabilities for calculating the adapted soft-Q loss
        action_probs = policy_dist.probs
        log_prob = F.log_softmax(logits, dim=1)
        return action, log_prob, action_probs


def linear_schedule(
    start_e: float, end_e: float, duration: int, t: int
):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


if __name__ == "__main__":
    import stable_baselines3 as sb3

    if sb3.__version__ < "2.0":
        raise ValueError(
            """Ongoing migration: run the following command to install the new dependencies:
poetry run pip install "stable_baselines3==2.0.0a1"
"""
        )
    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % (
            "\n".join(
                [
                    f"|{key}|{value}|"
                    for key, value in vars(args).items()
                ]
            )
        ),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device(
        "cuda" if torch.cuda.is_available() and args.cuda else "cpu"
    )

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [
            make_env(
                args.env_id,
                args.seed,
                0,
                args.capture_video,
                run_name,
            )
        ]
    )
    assert isinstance(
        envs.single_action_space, gym.spaces.Discrete
    ), "only discrete action space is supported"

    actor = Actor(envs).to(device)
    qf1 = QNetwork(envs).to(device)
    qf2 = QNetwork(envs).to(device)
    qf1_target = QNetwork(envs).to(device)
    qf2_target = QNetwork(envs).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())
    # TRY NOT TO MODIFY: eps=1e-4 increases numerical stability
    q_optimizer = optim.Adam(
        list(qf1.parameters()) + list(qf2.parameters()),
        lr=args.q_lr,
        eps=1e-4,
    )
    actor_optimizer = optim.Adam(
        list(actor.parameters()), lr=args.policy_lr, eps=1e-4
    )

    # Automatic entropy tuning
    if args.autotune:
        target_entropy = -0.98 * np.log(
            1 / envs.single_action_space.n
        )
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr, eps=1e-4)
    else:
        alpha = args.alpha

    envs.single_observation_space.dtype = np.float32
    rb = sb3.common.buffers.ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        handle_timeout_termination=False,
    )
    start_time = time.time()

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)

    # Track episode returns manually for progress reporting
    recent_episode_returns = []
    episode_rewards = np.zeros(envs.num_envs)
    episode_lengths = np.zeros(envs.num_envs)

    # Early stopping tracking
    best_mean_return = -float("inf")
    evaluations_below_threshold = 0
    for global_step in range(args.total_timesteps):
        # ALGO LOGIC: put action logic here
        if global_step < args.learning_starts:
            actions = np.array(
                [
                    envs.single_action_space.sample()
                    for _ in range(envs.num_envs)
                ]
            )
        else:
            actions, _, _ = actor.get_action(
                torch.Tensor(obs).to(device)
            )
            actions = actions.detach().cpu().numpy()

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = (
            envs.step(actions)
        )

        # Manually track episode statistics
        episode_rewards += rewards
        episode_lengths += 1

        # Check for episode completion
        for idx in range(envs.num_envs):
            if terminations[idx] or truncations[idx]:
                episode_return = episode_rewards[idx]
                episode_length = episode_lengths[idx]

                recent_episode_returns.append(episode_return)
                if len(recent_episode_returns) > 1000:
                    recent_episode_returns.pop(0)

                writer.add_scalar(
                    "charts/episodic_return",
                    episode_return,
                    global_step,
                )
                writer.add_scalar(
                    "charts/episodic_length",
                    episode_length,
                    global_step,
                )

                # Reset counters for this environment
                episode_rewards[idx] = 0
                episode_lengths[idx] = 0

        # TRY NOT TO MODIFY: save data to replay buffer; handle `final_observation`
        real_next_obs = next_obs.copy()
        if "final_observation" in infos:
            for idx, trunc in enumerate(truncations):
                if trunc:
                    real_next_obs[idx] = infos["final_observation"][
                        idx
                    ]
        rb.add(
            obs, real_next_obs, actions, rewards, terminations, infos
        )

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            if global_step % args.update_frequency == 0:
                data = rb.sample(args.batch_size)
                # CRITIC training
                with torch.no_grad():
                    _, next_state_log_pi, next_state_action_probs = (
                        actor.get_action(data.next_observations)
                    )
                    qf1_next_target = qf1_target(
                        data.next_observations
                    )
                    qf2_next_target = qf2_target(
                        data.next_observations
                    )
                    # we can use the action probabilities instead of MC sampling to estimate the expectation
                    min_qf_next_target = next_state_action_probs * (
                        torch.min(qf1_next_target, qf2_next_target)
                        - alpha * next_state_log_pi
                    )
                    # adapt Q-target for discrete Q-function
                    min_qf_next_target = min_qf_next_target.sum(dim=1)
                    next_q_value = data.rewards.flatten() + (
                        1 - data.dones.flatten()
                    ) * args.gamma * (min_qf_next_target)

                # use Q-values only for the taken actions
                qf1_values = qf1(data.observations)
                qf2_values = qf2(data.observations)
                qf1_a_values = qf1_values.gather(
                    1, data.actions.long()
                ).view(-1)
                qf2_a_values = qf2_values.gather(
                    1, data.actions.long()
                ).view(-1)
                qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
                qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
                qf_loss = qf1_loss + qf2_loss

                q_optimizer.zero_grad()
                qf_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(qf1.parameters()) + list(qf2.parameters()),
                    1.0,
                )
                q_optimizer.step()

                # ACTOR training
                _, log_pi, action_probs = actor.get_action(
                    data.observations
                )
                with torch.no_grad():
                    qf1_values = qf1(data.observations)
                    qf2_values = qf2(data.observations)
                    min_qf_values = torch.min(qf1_values, qf2_values)
                # no need for reparameterization, the expectation can be calculated for discrete actions
                actor_loss = (
                    action_probs * ((alpha * log_pi) - min_qf_values)
                ).mean()

                actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_optimizer.step()

                if args.autotune:
                    # re-use action probabilities for temperature loss
                    alpha_loss = (
                        action_probs.detach()
                        * (
                            -log_alpha.exp()
                            * (log_pi + target_entropy).detach()
                        )
                    ).mean()

                    a_optimizer.zero_grad()
                    alpha_loss.backward()
                    a_optimizer.step()
                    alpha = log_alpha.exp().item()

            # update the target networks
            if global_step % args.target_network_frequency == 0:
                for param, target_param in zip(
                    qf1.parameters(), qf1_target.parameters()
                ):
                    target_param.data.copy_(
                        args.tau * param.data
                        + (1 - args.tau) * target_param.data
                    )
                for param, target_param in zip(
                    qf2.parameters(), qf2_target.parameters()
                ):
                    target_param.data.copy_(
                        args.tau * param.data
                        + (1 - args.tau) * target_param.data
                    )

            if global_step % 100 == 0:
                writer.add_scalar(
                    "losses/qf1_values",
                    qf1_a_values.mean().item(),
                    global_step,
                )
                writer.add_scalar(
                    "losses/qf2_values",
                    qf2_a_values.mean().item(),
                    global_step,
                )
                writer.add_scalar(
                    "losses/qf1_loss", qf1_loss.item(), global_step
                )
                writer.add_scalar(
                    "losses/qf2_loss", qf2_loss.item(), global_step
                )
                writer.add_scalar(
                    "losses/qf_loss",
                    qf_loss.item() / 2.0,
                    global_step,
                )
                writer.add_scalar(
                    "losses/actor_loss",
                    actor_loss.item(),
                    global_step,
                )
                writer.add_scalar("losses/alpha", alpha, global_step)

                sps = int(global_step / (time.time() - start_time))

                # Print progress with mean episode return if available
                if len(recent_episode_returns) > 0:
                    mean_return = np.mean(recent_episode_returns)
                    print(
                        f"Step: {global_step:7d} | SPS: {sps:4d} | "
                        f"Mean Return (last {len(recent_episode_returns)} eps): {mean_return:7.2f} | "
                        f"Q-Loss: {qf_loss.item()/2.0:.4f} | "
                        f"Q-Val: {qf1_a_values.mean().item():.4f}"
                    )
                    writer.add_scalar(
                        "charts/mean_episodic_return",
                        mean_return,
                        global_step,
                    )

                    # Early stopping check
                    if (
                        args.early_stopping
                        and len(recent_episode_returns) >= 50
                    ):
                        if mean_return > best_mean_return:
                            best_mean_return = mean_return
                            evaluations_below_threshold = 0

                        if (
                            mean_return
                            >= args.early_stopping_threshold
                        ):
                            print(f"\n{'='*60}")
                            print(
                                f"Early stopping: Mean return {mean_return:.2f} >= threshold {args.early_stopping_threshold:.2f}"
                            )
                            print(
                                f"Training complete at step {global_step}"
                            )
                            print(f"{'='*60}\n")

                            if args.save_model:
                                model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
                                torch.save(
                                    (
                                        actor.state_dict(),
                                        qf1.state_dict(),
                                        qf2.state_dict(),
                                    ),
                                    model_path,
                                )
                                print(f"Model saved to {model_path}")

                            envs.close()
                            writer.close()
                            exit(0)

                        elif (
                            mean_return
                            < args.early_stopping_threshold
                        ):
                            evaluations_below_threshold += 1

                            # Optional: stop if stuck below threshold for too long
                            # if evaluations_below_threshold >= args.early_stopping_patience:
                            #     print(f"\nEarly stopping: Performance stuck below threshold")
                            #     break
                else:
                    print(
                        f"Step: {global_step:7d} | SPS: {sps:4d} | "
                        f"Q-Loss: {qf_loss.item()/2.0:.4f} | "
                        f"Actor-Loss: {actor_loss.item():.4f} | "
                        f"Alpha: {alpha:.4f} | "
                        f"Q-Val: {qf1_a_values.mean().item():.4f}"
                    )

                writer.add_scalar("charts/SPS", sps, global_step)
                if args.autotune:
                    writer.add_scalar(
                        "losses/alpha_loss",
                        alpha_loss.item(),
                        global_step,
                    )

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(
            (actor.state_dict(), qf1.state_dict(), qf2.state_dict()),
            model_path,
        )
        print(f"model saved to {model_path}")
    envs.close()
    writer.close()
