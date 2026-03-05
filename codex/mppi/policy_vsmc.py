from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .gridworld import GridWorld
from .models import Params, action_logits


@dataclass(frozen=True)
class VSMCConfig:
    """
    Controls one VSMC sweep.

    Notes:
    - `deterministic_policy=True` means each particle samples an action only on
      first state visit, then reuses it for repeated visits to that state.
    - `shared_dynamics=True` means particles share stochastic transitions for
      the same (state, action, visit-index) triple.
    """
    horizon: int
    num_particles: int
    ess_threshold_ratio: float = 0.5
    deterministic_policy: bool = True
    shared_dynamics: bool = True
    adaptive_resampling: bool = True
    force_resample_last_step: bool = True


@dataclass
class SweepTrace:
    """
    Trace of a single sweep, shaped mostly as [H, N, ...].

    Important fields for learning:
    - `features`: state features where proposal logits are evaluated.
    - `actions`: sampled/reused actions.
    - `first_visit_mask`: 1 only when action was newly sampled.
    - `rewards`: step rewards.
    - `resampled`: whether SMC resampling occurred at each step.
    """
    state_ids: jax.Array
    features: jax.Array
    actions: jax.Array
    first_visit_mask: jax.Array
    rewards: jax.Array
    log_weights: jax.Array
    log_mean_increments: jax.Array
    resampled: jax.Array


@dataclass(frozen=True)
class SweepCRN:
    """Common random numbers for one sweep.

    Shapes:
      action_u:   [H, N]
      step_u:     [H, N]
      step_v:     [H, N]
      resample_u: [H]
    """

    action_u: np.ndarray
    step_u: np.ndarray
    step_v: np.ndarray
    resample_u: np.ndarray


def _deep_copy_dict_list(dicts: List[Dict]) -> List[Dict]:
    return [dict(d) for d in dicts]


def _sample_categorical_u(probs: np.ndarray, u: float) -> int:
    # Naive pseudocode:
    # cum = 0
    # for i, p in enumerate(probs):
    #     cum += p
    #     if u < cum: return i
    # return last_index
    cum = 0.0
    for i, p in enumerate(probs.tolist()):
        cum += float(p)
        if u < cum:
            return i
    return len(probs) - 1


def _seed_from_key(key: jax.Array) -> int:
    # Convert once from JAX PRNGKey to host RNG seed.
    # After that, the sweep runs in NumPy/Python loops for performance/readability.
    return int(jax.random.randint(key, shape=(), minval=0, maxval=np.iinfo(np.int32).max))


def _systematic_resample_indices_u(probs: np.ndarray, u: float) -> List[int]:
    """Systematic resampling with a deterministic start offset."""
    # Naive pseudocode:
    # step = 1/N
    # i = -1; cum = 0
    # while out not full:
    #   if u < cum: out.append(i); u += step
    #   else: i = (i+1) mod N; cum += probs[i]
    n = probs.shape[0]
    step = 1.0 / float(n)
    i = -1
    cum = 0.0
    out: List[int] = []
    while len(out) != n:
        if np.isnan(cum):
            raise ValueError("cum is nan in resampling")
        if u < cum:
            out.append(i)
            u += step
        else:
            i = (i + 1) % n
            cum += float(probs[i])
    return out


def run_policy_vsmc_sweep(
    params: Params,
    env: GridWorld,
    cfg: VSMCConfig,
    key: jax.Array,
    crn: Optional[SweepCRN] = None,
    params_init: Optional[Params] = None,
) -> SweepTrace:
    """
    Run one SMC/VSMC sweep and return a full training trace.

    This function is intentionally imperative and explicit. It mirrors the paper
    algorithm:
    1) propose/reuse actions per particle and state,
    2) step dynamics (shared or independent),
    3) accumulate particle log-weights,
    4) adaptively resample by ESS, recording log-evidence increments.

    A compact naive sketch:

    # naive
    # states = [s0]*N
    # logw = zeros(N)
    # for t in 0..H-1:
    #   for particle i:
    #     if first visit of state in particle policy-memory:
    #       a ~ q_theta(a|s); record log q
    #     else:
    #       a = memoized action
    #     s' ~ P(.|s,a)  (shared or independent dynamics)
    #     inc = r(s,a,s') + log p(a) - log q(a|s)   [only when proposed]
    #     logw[i] += inc
    #   if ESS(logw) < threshold or t is last:
    #     logZ_t = logmeanexp(logw); resample; reset logw=0
    # return trace
    """
    rng = np.random.default_rng(_seed_from_key(key))
    states = [env.start_state for _ in range(cfg.num_particles)]
    memo_actions = [dict() for _ in range(cfg.num_particles)]
    visit_counts = [dict() for _ in range(cfg.num_particles)]
    transition_cache: Dict[Tuple[int, int, int], int] = {}

    h = cfg.horizon
    n = cfg.num_particles
    feat_dim = int(env.state_features(0).shape[0])

    step_features_all: List[np.ndarray] = []
    step_states_all: List[np.ndarray] = []
    step_actions_all: List[np.ndarray] = []
    step_first_visit_all: List[np.ndarray] = []
    step_rewards_all: List[np.ndarray] = []
    step_log_weights_all: List[np.ndarray] = []
    step_log_mean_increments_all: List[float] = []
    step_resampled_all: List[float] = []
    particle_log_weights = np.zeros((n,), dtype=np.float64)

    log_uniform_prior_action = -float(np.log(float(env.num_actions)))

    for t in range(h):
        # Per-time-step buffers (shape [N, ...]) that we later stack to [H, N, ...].
        step_features = np.zeros((n, feat_dim), dtype=np.float32)
        step_states = np.zeros((n,), dtype=np.int32)
        step_actions = np.zeros((n,), dtype=np.int32)
        step_first_visit = np.zeros((n,), dtype=np.float64)
        sampled_logq = np.zeros((n,), dtype=np.float64)
        step_rewards = np.zeros((n,), dtype=np.float64)
        next_states = [0] * n
        to_sample_idx: List[int] = []
        to_sample_feat: List[np.ndarray] = []

        # Phase A: collect states/features and detect which particles need a NEW
        # proposal draw at this state (first visit per particle memory).
        for i in range(n):
            s = states[i]
            feat = np.asarray(env.state_features(s), dtype=np.float32)
            step_features[i] = feat
            step_states[i] = s

            if cfg.deterministic_policy and s in memo_actions[i]:
                step_actions[i] = memo_actions[i][s]
            else:
                step_first_visit[i] = 1.0
                to_sample_idx.append(i)
                to_sample_feat.append(feat)

        if to_sample_idx:
            # Phase B: evaluate proposal network in batch for new proposals.
            #
            # Why batched here?
            # - avoids per-particle NN dispatch overhead
            # - preserves simple imperative sweep logic
            feat_batch = jnp.asarray(np.stack(to_sample_feat, axis=0), dtype=jnp.float32)
            logits_batch = np.asarray(action_logits(params, feat_batch), dtype=np.float32)
            if params_init is not None:
                # Learn logits relative to initialization.
                logits_batch = logits_batch - np.asarray(action_logits(params_init, feat_batch), dtype=np.float32)
            shifted = logits_batch.astype(np.float64) - np.max(logits_batch.astype(np.float64), axis=1, keepdims=True)
            probs_batch = np.exp(shifted)
            probs_batch = probs_batch / np.sum(probs_batch, axis=1, keepdims=True)
            log_probs_batch = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
            for local_i, particle_i in enumerate(to_sample_idx):
                probs = probs_batch[local_i]
                if crn is None:
                    u_action = float(rng.random())
                else:
                    u_action = float(crn.action_u[t, particle_i])
                a = _sample_categorical_u(probs, u_action)
                step_actions[particle_i] = a
                sampled_logq[particle_i] = float(log_probs_batch[local_i, a])
                if cfg.deterministic_policy:
                    # Deterministic-per-particle-policy:
                    # once sampled for a state, reuse this action on revisit.
                    memo_actions[particle_i][states[particle_i]] = a

        # Phase C: transition each particle and collect rewards.
        for i in range(n):
            s = states[i]
            a = int(step_actions[i])
            count_key = (s, a)
            # Transition cache key uses visit index *before* increment.
            ct = visit_counts[i].get(count_key, 0)
            visit_counts[i][count_key] = ct + 1

            if cfg.shared_dynamics:
                # Shared dynamics means:
                # the ct-th transition from (s,a) is shared across particles.
                # This reduces transition noise between particles.
                trans_key = (s, a, ct)
                if trans_key in transition_cache:
                    s_next = transition_cache[trans_key]
                else:
                    if crn is None:
                        s_next, _ = env.step_np(rng, s, a)
                    else:
                        s_next = env.sample_next_state_uv(
                            s,
                            a,
                            float(crn.step_u[t, i]),
                            float(crn.step_v[t, i]),
                        )
                    transition_cache[trans_key] = s_next
            else:
                if crn is None:
                    s_next, _ = env.step_np(rng, s, a)
                else:
                    s_next = env.sample_next_state_uv(
                        s,
                        a,
                        float(crn.step_u[t, i]),
                        float(crn.step_v[t, i]),
                    )

            r = float(env.transition_reward(s, a, s_next))
            next_states[i] = s_next
            step_rewards[i] = r

        # Phase D: update particle log-weights.
        #
        # Increment for particle i:
        #   reward
        # + prior_logprob(action)         [only when proposed]
        # - proposal_logprob(action|state)[only when proposed]
        #
        # Here prior is uniform over actions => log(1/|A|).
        step_inc = step_rewards + (log_uniform_prior_action * step_first_visit) - sampled_logq
        particle_log_weights = particle_log_weights + step_inc

        step_features_all.append(step_features)
        step_states_all.append(step_states)
        step_actions_all.append(step_actions.copy())
        step_first_visit_all.append(step_first_visit.copy())
        step_rewards_all.append(step_rewards.copy())
        step_log_weights_all.append(particle_log_weights.copy())

        # Phase E: ESS check and optional systematic resampling.
        maxw = float(np.max(particle_log_weights))
        w = np.exp(particle_log_weights - maxw)
        probs_w = w / np.sum(w)
        ess = 1.0 / float(np.sum(probs_w * probs_w))
        do_resample = (
            (not cfg.adaptive_resampling)
            or (ess < cfg.ess_threshold_ratio * n)
            or (cfg.force_resample_last_step and t == h - 1)
        )

        if do_resample:
            # log evidence increment at this resampling step:
            #   log( (1/N) * sum_i exp(logw_i) )
            l_t = float(np.log(np.sum(w)) + maxw - np.log(float(n)))
            step_log_mean_increments_all.append(l_t)
            step_resampled_all.append(1.0)
            if crn is None:
                u_resample = float(rng.random())
            else:
                u_resample = float(crn.resample_u[t])
            idx_list = _systematic_resample_indices_u(probs_w, u_resample)
            memo_actions_copy = _deep_copy_dict_list(memo_actions)
            visit_counts_copy = _deep_copy_dict_list(visit_counts)
            states = [next_states[j] for j in idx_list]
            memo_actions = [memo_actions_copy[j] for j in idx_list]
            visit_counts = [visit_counts_copy[j] for j in idx_list]
            particle_log_weights = np.zeros_like(particle_log_weights, dtype=np.float64)
        else:
            states = next_states
            step_log_mean_increments_all.append(0.0)
            step_resampled_all.append(0.0)

    return SweepTrace(
        state_ids=jnp.asarray(np.stack(step_states_all, axis=0), dtype=jnp.int32),
        features=jnp.asarray(np.stack(step_features_all, axis=0), dtype=jnp.float32),
        actions=jnp.asarray(np.stack(step_actions_all, axis=0), dtype=jnp.int32),
        first_visit_mask=jnp.asarray(np.stack(step_first_visit_all, axis=0), dtype=jnp.float32),
        rewards=jnp.asarray(np.stack(step_rewards_all, axis=0), dtype=jnp.float32),
        log_weights=jnp.asarray(np.stack(step_log_weights_all, axis=0), dtype=jnp.float32),
        log_mean_increments=jnp.asarray(np.array(step_log_mean_increments_all, dtype=np.float32)),
        resampled=jnp.asarray(np.array(step_resampled_all, dtype=np.float32)),
    )


def surrogate_objective(params: Params, trace: SweepTrace, num_actions: int) -> jax.Array:
    return surrogate_objective_from_arrays(
        params,
        trace.features,
        trace.actions,
        trace.first_visit_mask,
        trace.rewards,
        trace.resampled,
        num_actions,
        None,
    )


def surrogate_objective_from_arrays(
    params: Params,
    features: jax.Array,
    actions: jax.Array,
    first_visit_mask: jax.Array,
    rewards: jax.Array,
    resampled: jax.Array,
    num_actions: int,
    params_init: Optional[Params] = None,
) -> jax.Array:
    """
    Surrogate objective used for optimization (to maximize).

    Objective structure:
    - pathwise log-evidence term: log Z_hat
    - score-function correction:  sum_t stopgrad(logZ_suffix_t) * g_t
      where g_t = sum_i log q(a_t^i | s_t^i) on first visits.

    Compact naive sketch:

    # naive
    # for t:
    #   inc_t[i] = r_t[i] + log p(a_t[i]) - log q_t[i]   (first visits only)
    #   logw += inc_t
    #   if resampled[t]:
    #       ell_t = logmeanexp(logw)
    #       logw = 0
    #   else:
    #       ell_t = 0
    # logZ = sum_t ell_t
    # suffix_t = ell_t + ell_{t+1} + ... + ell_{H-1}
    # return logZ + sum_t stopgrad(suffix_t) * g_t
    """
    h, n, f = features.shape
    flat_features = features.reshape((h * n, f))
    logits = action_logits(params, flat_features).reshape((h, n, num_actions))
    if params_init is not None:
        # Relative-logit parameterization (theta - theta0).
        logits = logits - action_logits(params_init, flat_features).reshape((h, n, num_actions))
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    selected_logq = jnp.take_along_axis(log_probs, actions[..., None], axis=-1).squeeze(-1)
    selected_logq = selected_logq * first_visit_mask

    log_uniform_prior_action = -jnp.log(float(num_actions))
    step_incs = rewards + (log_uniform_prior_action * first_visit_mask) - selected_logq
    log_n = jnp.log(float(n))

    # Accumulate particle log-weights and emit evidence increments only when
    # resampling fires. This matches adaptive-resampling SMC semantics.
    def scan_step(logw, inputs):
        inc_t, resampled_t = inputs
        logw = logw + inc_t
        ell_t = jnp.where(resampled_t > 0.5, jax.scipy.special.logsumexp(logw) - log_n, 0.0)
        logw = jnp.where(resampled_t > 0.5, jnp.zeros_like(logw), logw)
        return logw, ell_t

    _, ell = jax.lax.scan(scan_step, jnp.zeros((n,), dtype=step_incs.dtype), (step_incs, resampled))
    log_z = jnp.sum(ell)

    # suffix[t] = ell[t] + ... + ell[H-1]
    log_z_suffix = jnp.flip(jnp.cumsum(jnp.flip(ell)))
    g_t = jnp.sum(selected_logq, axis=1)
    # stop_gradient on suffix gives the score-function form without allowing
    # gradients to flow "through the reward path" via suffix accumulation.
    return log_z + jnp.sum(jax.lax.stop_gradient(log_z_suffix) * g_t)
