from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import jax
import jax.numpy as jnp


Params = List[dict]


def init_mlp_params(
    key: jax.Array,
    input_dim: int,
    hidden_sizes: Sequence[int],
    output_dim: int,
    scale: float | None = None,
) -> Params:
    dims = [input_dim, *hidden_sizes, output_dim]
    keys = jax.random.split(key, len(dims) - 1)
    params: Params = []
    for k, d_in, d_out in zip(keys, dims[:-1], dims[1:]):
        w_key, _ = jax.random.split(k)
        # MLP initialization: Kaiming/He normal.
        # A caller can still force a custom fixed scale via `scale=...`.
        std = jnp.sqrt(jnp.array(2.0 / float(d_in), dtype=jnp.float32)) if scale is None else jnp.array(scale, dtype=jnp.float32)
        w = jax.random.normal(w_key, (d_in, d_out), dtype=jnp.float32) * std
        b = jnp.zeros((d_out,), dtype=jnp.float32)
        params.append({"w": w, "b": b})
    return params


def mlp_apply(params: Params, x: jax.Array) -> jax.Array:
    h = x
    for i, layer in enumerate(params):
        h = h @ layer["w"] + layer["b"]
        if i != len(params) - 1:
            h = jax.nn.relu(h)
    return h


def action_logits(params: Params, features: jax.Array) -> jax.Array:
    if features.ndim == 1:
        return mlp_apply(params, features)
    return jax.vmap(lambda f: mlp_apply(params, f))(features)


def action_probs(params: Params, features: jax.Array) -> jax.Array:
    return jax.nn.softmax(action_logits(params, features), axis=-1)


@dataclass
class AdamState:
    t: int
    m: Params
    v: Params


def _zeros_like_tree(tree):
    return jax.tree_util.tree_map(jnp.zeros_like, tree)


def init_adam(params: Params) -> AdamState:
    return AdamState(t=0, m=_zeros_like_tree(params), v=_zeros_like_tree(params))


def adam_step(
    params: Params,
    grads: Params,
    state: AdamState,
    lr: float = 3e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    ascent: bool = True,
):
    sign = 1.0 if ascent else -1.0
    t = state.t + 1
    m = jax.tree_util.tree_map(lambda m_, g: beta1 * m_ + (1.0 - beta1) * g, state.m, grads)
    v = jax.tree_util.tree_map(lambda v_, g: beta2 * v_ + (1.0 - beta2) * (g * g), state.v, grads)

    bias_m = 1.0 - beta1**t
    bias_v = 1.0 - beta2**t

    params_next = jax.tree_util.tree_map(
        lambda p, m_, v_: p + sign * lr * ((m_ / bias_m) / (jnp.sqrt(v_ / bias_v) + eps)),
        params,
        m,
        v,
    )
    return params_next, AdamState(t=t, m=m, v=v)
