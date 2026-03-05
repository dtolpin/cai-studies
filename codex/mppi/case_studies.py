from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .gridworld import GridWorld, GridWorldSpec
from .models import Params, action_logits, adam_step, init_adam, init_mlp_params
from .policy_vsmc import VSMCConfig, run_policy_vsmc_sweep, surrogate_objective_from_arrays
from .visualization import save_policy_cross_png


@dataclass(frozen=True)
class TrainConfig:
    iterations: int = 800
    learning_rate: float = 3e-3
    hidden_sizes: Tuple[int, ...] = (64, 64)
    horizon: int = 20
    num_particles: int = 64
    seed: int = 0


def train_policy(
    env: GridWorld,
    train_cfg: TrainConfig,
    vsmc_cfg: VSMCConfig,
) -> Tuple[Params, List[float]]:
    key = jax.random.PRNGKey(train_cfg.seed)
    feat_dim = int(env.state_features(0).shape[0])
    key, k_init = jax.random.split(key)
    params = init_mlp_params(k_init, feat_dim, train_cfg.hidden_sizes, env.num_actions)
    opt_state = init_adam(params)

    history: List[float] = []
    grad_fn = jax.jit(
        jax.value_and_grad(
            lambda p, f, a, m, r, rs: surrogate_objective_from_arrays(
                p, f, a, m, r, rs, env.num_actions
            )
        )
    )

    for _ in range(train_cfg.iterations):
        key, k_sweep = jax.random.split(key)
        trace = run_policy_vsmc_sweep(params, env, vsmc_cfg, k_sweep)
        obj, grads = grad_fn(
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
            lr=train_cfg.learning_rate,
            ascent=True,
        )
        history.append(float(obj))
    return params, history


def evaluate_policy(
    env: GridWorld,
    params: Params,
    params_init: Params | None = None,
    episodes: int = 256,
    seed: int = 0,
) -> Dict:
    rng = np.random.default_rng(seed)
    all_features = env.all_state_features()
    logits = np.asarray(action_logits(params, all_features), dtype=np.float32)
    if params_init is not None:
        logits = logits - np.asarray(action_logits(params_init, all_features), dtype=np.float32)
    ex = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = ex / np.sum(ex, axis=1, keepdims=True)

    returns = []
    occupancy = np.zeros((env.num_states,), dtype=np.float32)

    for _ in range(episodes):
        s = env.start_state
        ret = 0.0
        visited = np.zeros((env.num_states,), dtype=np.float32)
        visited[s] = 1.0
        for _ in range(env.spec.horizon):
            p = probs[s]
            a = int(rng.choice(env.num_actions, p=p))
            s_next, r = env.step_np(rng, s, a)
            ret += r
            visited[s_next] = 1.0
            s = s_next
        occupancy = occupancy + visited
        returns.append(ret)

    occupancy = occupancy / np.sum(occupancy)
    start_action_probs = probs[env.start_state].tolist()
    returns_np = np.asarray(returns, dtype=np.float32)
    return {
        "mean_return": float(np.mean(returns_np)),
        "std_return": float(np.std(returns_np)),
        "start_action_probs": start_action_probs,
        "occupancy": occupancy.reshape((env.spec.n_rows, env.spec.n_cols)).tolist(),
        "policy": probs.reshape((env.spec.n_rows, env.spec.n_cols, env.num_actions)).tolist(),
    }


def gridworld_specs() -> Dict[str, GridWorldSpec]:
    start = (0, 0)  # (1,1) in paper/user coordinates
    goal = ((3, 3),)  # (4,4)
    multimodal_red = ((1, 1), (1, 2), (2, 1), (2, 2))  # (2,2)-(3,3)

    unimodal_red = (
        (2, 0),  # (3,1)
        (3, 0),  # (4,1)
        (3, 1),  # (4,2)
        (0, 2),  # (1,3)
        (0, 3),  # (1,4)
        (1, 3),  # (2,4)
    )

    return {
        "flat": GridWorldSpec(
            n_rows=4,
            n_cols=4,
            start=start,
            goal_cells=goal,
            p_succ=0.8,
            horizon=20,
        ),
        "unimodal": GridWorldSpec(
            n_rows=4,
            n_cols=4,
            start=start,
            goal_cells=goal,
            red_cells=unimodal_red,
            red_reward=-1.0,
            p_succ=0.8,
            horizon=20,
        ),
        "multimodal": GridWorldSpec(
            n_rows=4,
            n_cols=4,
            start=start,
            goal_cells=goal,
            red_cells=multimodal_red,
            red_reward=-1.0,
            p_succ=0.8,
            horizon=20,
        ),
        "shared_vs_independent": GridWorldSpec(
            n_rows=2,
            n_cols=3,
            start=(0, 1),  # (1,2)
            goal_cells=((1, 2),),  # (2,3)
            swamp_cells=((0, 2),),  # (1,3)
            p_succ=0.5,
            horizon=10,
        ),
    }


def run_case_studies(output_dir: str, seed: int = 0, save_visualizations: bool = True):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    vis_dir = out / "policy_maps"
    if save_visualizations:
        vis_dir.mkdir(parents=True, exist_ok=True)

    specs = gridworld_specs()
    results = {}

    for name in ("flat", "unimodal", "multimodal"):
        env = GridWorld(specs[name])
        tcfg = TrainConfig(seed=seed, horizon=env.spec.horizon)
        vcfg = VSMCConfig(
            horizon=env.spec.horizon,
            num_particles=tcfg.num_particles,
            deterministic_policy=True,
            shared_dynamics=True,
            adaptive_resampling=True,
        )
        params, history = train_policy(env, tcfg, vcfg)
        eval_stats = evaluate_policy(env, params, episodes=256, seed=seed + 10)
        eval_stats["objective_history"] = history
        results[name] = eval_stats
        if save_visualizations:
            save_policy_cross_png(
                eval_stats["policy"],
                env.spec,
                vis_dir / f"{name}_policy.png",
                occupancy=eval_stats["occupancy"],
                title=f"{name} policy",
            )

    # Ablation: deterministic policy consistency.
    env = GridWorld(specs["multimodal"])
    tcfg = TrainConfig(seed=seed + 100, horizon=env.spec.horizon)
    vcfg_det = VSMCConfig(
        horizon=env.spec.horizon,
        num_particles=tcfg.num_particles,
        deterministic_policy=True,
        shared_dynamics=True,
        adaptive_resampling=True,
    )
    vcfg_nondet = VSMCConfig(
        horizon=env.spec.horizon,
        num_particles=tcfg.num_particles,
        deterministic_policy=False,
        shared_dynamics=True,
        adaptive_resampling=True,
    )
    params_det, _ = train_policy(env, tcfg, vcfg_det)
    params_nondet, _ = train_policy(env, tcfg, vcfg_nondet)
    results["ablation_deterministic_consistency"] = {
        "deterministic_enforced": evaluate_policy(env, params_det, seed=seed + 101),
        "deterministic_not_enforced": evaluate_policy(env, params_nondet, seed=seed + 102),
    }
    if save_visualizations:
        save_policy_cross_png(
            results["ablation_deterministic_consistency"]["deterministic_enforced"]["policy"],
            env.spec,
            vis_dir / "ablation_deterministic_enforced.png",
            occupancy=results["ablation_deterministic_consistency"]["deterministic_enforced"]["occupancy"],
            title="ablation: deterministic enforced",
        )
        save_policy_cross_png(
            results["ablation_deterministic_consistency"]["deterministic_not_enforced"]["policy"],
            env.spec,
            vis_dir / "ablation_deterministic_not_enforced.png",
            occupancy=results["ablation_deterministic_consistency"]["deterministic_not_enforced"]["occupancy"],
            title="ablation: deterministic not enforced",
        )

    # Ablation: shared vs independent dynamics on the small slippery instance.
    env_small = GridWorld(specs["shared_vs_independent"])
    tcfg_small = TrainConfig(
        seed=seed + 200,
        iterations=600,
        horizon=env_small.spec.horizon,
        num_particles=64,
    )
    vcfg_shared = VSMCConfig(
        horizon=env_small.spec.horizon,
        num_particles=tcfg_small.num_particles,
        deterministic_policy=True,
        shared_dynamics=True,
        adaptive_resampling=True,
    )
    vcfg_ind = VSMCConfig(
        horizon=env_small.spec.horizon,
        num_particles=tcfg_small.num_particles,
        deterministic_policy=True,
        shared_dynamics=False,
        adaptive_resampling=True,
    )
    p_shared, _ = train_policy(env_small, tcfg_small, vcfg_shared)
    p_ind, _ = train_policy(env_small, tcfg_small, vcfg_ind)
    results["ablation_shared_vs_independent"] = {
        "shared_dynamics": evaluate_policy(env_small, p_shared, seed=seed + 201),
        "independent_dynamics": evaluate_policy(env_small, p_ind, seed=seed + 202),
    }
    if save_visualizations:
        save_policy_cross_png(
            results["ablation_shared_vs_independent"]["shared_dynamics"]["policy"],
            env_small.spec,
            vis_dir / "ablation_shared_dynamics.png",
            occupancy=results["ablation_shared_vs_independent"]["shared_dynamics"]["occupancy"],
            title="ablation: shared dynamics",
        )
        save_policy_cross_png(
            results["ablation_shared_vs_independent"]["independent_dynamics"]["policy"],
            env_small.spec,
            vis_dir / "ablation_independent_dynamics.png",
            occupancy=results["ablation_shared_vs_independent"]["independent_dynamics"]["occupancy"],
            title="ablation: independent dynamics",
        )

    with (out / "gridworld_case_studies.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
