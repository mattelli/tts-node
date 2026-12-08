# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Span the Transformers 5.x model-authoring API.

The vendored Qwen3-TTS code targets Transformers' *internal* authoring API, and
several of those internals moved during the 5.x series. Upstream `qwen-tts`
sidesteps this by pinning ``transformers==4.57.3``, which cannot coexist with
InvokeAI 7.x (``transformers>=5.10.4,<5.11``). Rather than pin, each helper below
detects what the installed release actually provides, by introspection rather
than version comparison, so back-ports and forks behave correctly too.

The internals that moved:

=================================  ==================================================
``check_model_inputs``             became a bare decorator; 5.1 split its work out
                                   into ``merge_with_config_defaults``.
``ROPE_INIT_FUNCTIONS["default"]`` removed; 5.6 added ``"proportional"`` as the
                                   equivalent, but nothing fills 5.0-5.5.
``create_causal_mask``             ``input_embeds`` -> ``inputs_embeds`` (5.2),
                                   dropped ``cache_position`` (5.9), and grew a
                                   required ``cache`` argument (replacing the
                                   deprecated ``past_key_values`` alias).
``PretrainedConfig.pad_token_id``  no longer defaulted to ``None``.
``MimiModel.upsample`` /           became read-only properties delegating into
``.decoder_transformer``           ``.decoder``.
=================================  ==================================================
"""

from __future__ import annotations

import inspect
from functools import lru_cache
from typing import Any, Callable

import torch
from transformers.masking_utils import create_causal_mask as _create_causal_mask
from transformers.masking_utils import (
    create_sliding_window_causal_mask as _create_sliding_window_causal_mask,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


def check_model_inputs() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Return the decorator that populates a forward's config-derived defaults.

    5.0 exposed ``check_model_inputs`` as a factory (``@check_model_inputs()``);
    5.1 split its work out into ``merge_with_config_defaults`` and kept the old
    name as a deprecated alias. This wrapper yields a usable decorator on either.
    """
    from transformers.utils import generic

    impl = getattr(generic, "merge_with_config_defaults", None)
    if impl is not None:
        return impl
    return generic.check_model_inputs()


def default_rope_parameters(
    config: Any,
    device: torch.device | None = None,
    seq_len: int | None = None,
    layer_type: str | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, float]:
    """Inverse frequencies for plain, unscaled RoPE.

    Reproduces the 4.57.x ``"default"`` initializer, which 5.x removed from
    ``ROPE_INIT_FUNCTIONS``. It is reimplemented here rather than aliased to
    ``"proportional"`` so it does not depend on that entry's extra machinery
    (``standardize_rope_params`` / ``rope_parameters``), which the vendored
    configs -- still written against the old ``rope_scaling`` dict -- do not
    populate.
    """
    base = getattr(config, "rope_theta", 10000.0)
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
    )
    return inv_freq, 1.0


def rope_init_fn(rope_type: str) -> Callable[..., tuple[torch.Tensor, float]]:
    """Resolve a RoPE initializer without mutating Transformers' global registry."""
    if rope_type in ROPE_INIT_FUNCTIONS:
        return ROPE_INIT_FUNCTIONS[rope_type]
    if rope_type == "default":
        return default_rope_parameters
    raise KeyError(f"unknown rope_type {rope_type!r}")


def pad_token_id_of(config: Any) -> int | None:
    """Return ``config.pad_token_id``, or ``None`` where the base config omits it.

    4.57.x's ``PretrainedConfig`` always defined this, defaulting to ``None``;
    5.x removed it. The value reaches ``nn.Embedding`` as ``padding_idx``, so
    preserving ``None`` rather than substituting a codec id keeps the embedding
    tables identical across versions.
    """
    return getattr(config, "pad_token_id", None)


@lru_cache(maxsize=8)
def _mask_signature(fn: Callable[..., Any]) -> tuple[str, str | None, bool, bool]:
    """Introspect a mask builder's parameter names.

    Returns ``(embeds_name, cache_name, takes_cache_position, takes_position_ids)``.
    The embeddings parameter was renamed ``input_embeds`` -> ``inputs_embeds`` in
    5.2 and ``cache_position`` was dropped in 5.9, while the cache argument was
    renamed ``past_key_values`` -> ``cache``; none of these can be inferred from
    the others.
    """
    params = inspect.signature(fn).parameters
    embeds_name = "inputs_embeds" if "inputs_embeds" in params else "input_embeds"
    if "cache" in params:
        cache_name: str | None = "cache"
    elif "past_key_values" in params:
        cache_name = "past_key_values"
    else:
        cache_name = None
    return embeds_name, cache_name, "cache_position" in params, "position_ids" in params


def _mask_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(kwargs)
    embeds = kwargs.pop("inputs_embeds", None)
    if embeds is None:
        embeds = kwargs.pop("input_embeds", None)
    else:
        kwargs.pop("input_embeds", None)
    cache = kwargs.pop("past_key_values", None)
    cache_position = kwargs.pop("cache_position", None)

    embeds_name, cache_name, takes_cache_position, takes_position_ids = _mask_signature(fn)
    kwargs[embeds_name] = embeds
    if cache_name is not None:
        kwargs[cache_name] = cache
    if takes_cache_position:
        kwargs["cache_position"] = cache_position
    if not takes_position_ids:
        kwargs.pop("position_ids", None)
    return kwargs


def create_causal_mask(**kwargs: Any) -> Any:
    """Version-agnostic :func:`transformers.masking_utils.create_causal_mask`."""
    return _create_causal_mask(**_mask_kwargs(_create_causal_mask, kwargs))


def create_sliding_window_causal_mask(**kwargs: Any) -> Any:
    """Version-agnostic :func:`transformers.masking_utils.create_sliding_window_causal_mask`."""
    return _create_sliding_window_causal_mask(**_mask_kwargs(_create_sliding_window_causal_mask, kwargs))
