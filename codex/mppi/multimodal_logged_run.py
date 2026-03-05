from __future__ import annotations

import argparse
import csv
import json
import random
from collections import deque
from pathlib import Path

import jax
import numpy as np

from .case_studies import TrainConfig, evaluate_policy, gridworld_specs
from .gridworld import GridWorld
from .models import adam_step, init_adam, init_mlp_params
from .policy_vsmc import VSMCConfig, run_policy_vsmc_sweep, surrogate_objective_from_arrays
from .visualization import save_policy_cross_png


def run_multimodal_logged_experiment(
    output_dir: str,
    seed: int | None = None,
    iterations: int = 10_000,
    eval_every: int = 100,
    eval_rollouts: int = 1_000,
    num_particles: int = 10,
    learning_rate: float = 1e-4,
    mean_log_window: int = 100,
    warmup_iters: int = 1000,
):
    if seed is None:
        seed = random.SystemRandom().randrange(0, 2**31 - 1)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    vis_dir = out / "policy_maps"
    vis_dir.mkdir(parents=True, exist_ok=True)

    env = GridWorld(gridworld_specs()["multimodal"])
    train_cfg = TrainConfig(
        iterations=iterations,
        learning_rate=learning_rate,
        num_particles=num_particles,
        seed=seed,
        horizon=env.spec.horizon,
    )
    vsmc_cfg = VSMCConfig(
        horizon=env.spec.horizon,
        num_particles=num_particles,
        deterministic_policy=True,
        shared_dynamics=True,
        adaptive_resampling=True,
    )

    config_path = out / "multimodal_experiment_config.json"
    config_path.write_text(
        json.dumps(
            {
                "seed": seed,
                "iterations": iterations,
                "eval_every": eval_every,
                "eval_rollouts": eval_rollouts,
                "num_particles": num_particles,
                "learning_rate": learning_rate,
                "mean_log_window": mean_log_window,
                "warmup_iters": warmup_iters,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    key = jax.random.PRNGKey(seed)
    feat_dim = int(env.state_features(0).shape[0])
    key, k_init = jax.random.split(key)
    params = init_mlp_params(k_init, feat_dim, train_cfg.hidden_sizes, env.num_actions)
    params_init = jax.tree_util.tree_map(lambda x: x.copy(), params)
    opt_state = init_adam(params)
    grad_fn = jax.jit(
        jax.value_and_grad(
            lambda p, f, a, m, r, rs: surrogate_objective_from_arrays(
                p, f, a, m, r, rs, env.num_actions, params_init
            )
        )
    )
    recent_log_z_hat = deque(maxlen=mean_log_window)
    gamma = 1.0 - 1.0 / max(2.0, float(min(100, max(1, iterations // 10))))
    elogz = None
    elogz_best = None
    params_best = jax.tree_util.tree_map(lambda x: x.copy(), params)
    current_lr = learning_rate
    min_lr = learning_rate * 0.1
    decay = (min_lr / learning_rate) ** (1.0 / float(max(1, iterations)))

    log_path = out / "multimodal_training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iteration",
                "expected_return_1000_rollouts",
                f"mean_log_z_hat_last_{mean_log_window}_train_sweeps",
                "mean_policy_l1_from_mean",
                "max_policy_l1_from_mean",
                "mean_policy_entropy",
            ]
        )
        f.flush()

        for it in range(iterations + 1):
            if it % eval_every == 0:
                eval_stats = evaluate_policy(
                    env,
                    params,
                    params_init=params_init,
                    episodes=eval_rollouts,
                    seed=seed + 100_000 + it,
                )
                if len(recent_log_z_hat) == 0:
                    mean_log_z_hat = float("nan")
                else:
                    mean_log_z_hat = float(sum(recent_log_z_hat) / len(recent_log_z_hat))
                policy_np = np.asarray(eval_stats["policy"], dtype=np.float32).reshape((-1, env.num_actions))
                mean_policy = np.mean(policy_np, axis=0, keepdims=True)
                l1 = np.sum(np.abs(policy_np - mean_policy), axis=1)
                eps = 1e-8
                ent = -np.sum(policy_np * np.log(np.clip(policy_np, eps, 1.0)), axis=1)
                mean_l1 = float(np.mean(l1))
                max_l1 = float(np.max(l1))
                mean_ent = float(np.mean(ent))
                writer.writerow(
                    [
                        it,
                        eval_stats["mean_return"],
                        mean_log_z_hat,
                        mean_l1,
                        max_l1,
                        mean_ent,
                    ]
                )
                f.flush()
                (vis_dir / "multimodal_policy_latest.json").write_text(
                    json.dumps(eval_stats["policy"]),
                    encoding="utf-8",
                )
                save_policy_cross_png(
                    eval_stats["policy"],
                    env.spec,
                    vis_dir / "multimodal_policy_latest.png",
                    occupancy=eval_stats["occupancy"],
                    title=f"multimodal policy @ iter {it}",
                )
                print(
                    f"iter={it:05d} expected_return={eval_stats['mean_return']:.6f} "
                    f"mean_log_z_hat_last_{mean_log_window}={mean_log_z_hat:.6f} "
                    f"policy_l1_mean={mean_l1:.4f} policy_l1_max={max_l1:.4f} "
                    f"policy_entropy_mean={mean_ent:.4f}",
                    flush=True,
                )

            if it == iterations:
                break

            key, k_sweep = jax.random.split(key)
            trace = run_policy_vsmc_sweep(params, env, vsmc_cfg, k_sweep, params_init=params_init)
            recent_log_z_hat.append(float(trace.log_mean_increments.sum()))
            logz = float(trace.log_mean_increments.sum())
            if elogz is None:
                elogz = logz
                elogz_best = logz
            else:
                elogz = gamma * elogz + (1.0 - gamma) * logz
            if it < warmup_iters or (elogz_best is not None and elogz > elogz_best):
                elogz_best = elogz
                params_best = jax.tree_util.tree_map(lambda x: x.copy(), params)
            _, grads = grad_fn(
                params,
                trace.features,
                trace.actions,
                trace.first_visit_mask,
                trace.rewards,
                trace.resampled,
            )
            params, opt_state = adam_step(
                params,
                grads,
                opt_state,
                lr=current_lr,
                ascent=True,
            )
            current_lr *= decay

    params = params_best
    final_eval = evaluate_policy(
        env,
        params,
        params_init=params_init,
        episodes=eval_rollouts,
        seed=seed + 300_000,
    )
    save_policy_cross_png(
        final_eval["policy"],
        env.spec,
        vis_dir / "multimodal_policy_final.png",
        occupancy=final_eval["occupancy"],
        title="multimodal final policy",
    )
    (out / "multimodal_final_metrics.json").write_text(
        json.dumps(final_eval, indent=2),
        encoding="utf-8",
    )

    return {
        "log_path": str(log_path),
        "final_metrics_path": str(out / "multimodal_final_metrics.json"),
        "final_policy_png": str(vis_dir / "multimodal_policy_final.png"),
    }


def main():
    parser = argparse.ArgumentParser(description="Run multimodal-only training with ongoing logging.")
    parser.add_argument("--output-dir", type=str, default="outputs/multimodal_long_run")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-rollouts", type=int, default=1_000)
    parser.add_argument("--num-particles", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--mean-log-window", type=int, default=100)
    parser.add_argument("--warmup-iters", type=int, default=1000)
    args = parser.parse_args()

    run_multimodal_logged_experiment(
        output_dir=args.output_dir,
        seed=args.seed,
        iterations=args.iterations,
        eval_every=args.eval_every,
        eval_rollouts=args.eval_rollouts,
        num_particles=args.num_particles,
        learning_rate=args.learning_rate,
        mean_log_window=args.mean_log_window,
        warmup_iters=args.warmup_iters,
    )


if __name__ == "__main__":
    main()
