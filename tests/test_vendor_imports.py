"""Vendored Qwen3-TTS package: imports and Transformers-5 compatibility.

.. important::
   This test imports the vendored package, which in turn imports its runtime
   dependencies (``librosa``, ``torchaudio``, ``einops``, ...). It therefore has
   to run **inside the InvokeAI environment**, after

       pip install -r requirements.txt

   Outside such an environment the import-dependent tests skip themselves, so
   the file is still safe to collect anywhere.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

_COMPAT_PATH = Path(__file__).resolve().parent.parent / "vendor" / "qwen_tts" / "core" / "_compat.py"


def _load_compat() -> ModuleType:
    """Load `_compat` straight from its file.

    Importing it as ``vendor.qwen_tts.core._compat`` would execute the package's
    ``__init__``, which pulls in the heavy runtime dependencies. `_compat` itself
    only needs Transformers and torch, so loading it by path keeps the shim's own
    tests runnable outside the InvokeAI environment.
    """
    spec = importlib.util.spec_from_file_location("_qwen_tts_compat_under_test", _COMPAT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The vendored package needs these at import time. Missing ones mean we are not
# in the InvokeAI environment, and the import-dependent tests are skipped.
#
# `torchaudio`, `sox` and `einops` are deliberately NOT listed: they belong to
# the 25 Hz tokenizer (the voice-clone path), which the vendored code imports
# lazily, so the 12 Hz CustomVoice path must work without them.
_RUNTIME_DEPS = ["librosa", "soundfile"]
_missing = [name for name in _RUNTIME_DEPS if importlib.util.find_spec(name) is None]

requires_runtime = pytest.mark.skipif(
    bool(_missing),
    reason=f"not in the InvokeAI environment; missing: {', '.join(_missing)}",
)


def test_compat_module_imports_without_runtime_deps() -> None:
    """`_compat` only needs Transformers + torch, so it imports anywhere."""
    _compat = _load_compat()

    assert callable(_compat.check_model_inputs)
    assert callable(_compat.rope_init_fn)
    assert callable(_compat.pad_token_id_of)
    assert callable(_compat.create_causal_mask)
    assert callable(_compat.create_sliding_window_causal_mask)


def test_rope_init_fn_resolves_default_without_touching_the_registry() -> None:
    """5.x dropped ROPE_INIT_FUNCTIONS['default']; the shim must still resolve it."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    _compat = _load_compat()

    fn = _compat.rope_init_fn("default")
    assert callable(fn)
    # The shim must not have mutated Transformers' global registry.
    assert "default" not in ROPE_INIT_FUNCTIONS


def test_rope_init_fn_rejects_unknown_types() -> None:
    _compat = _load_compat()

    with pytest.raises(KeyError):
        _compat.rope_init_fn("definitely-not-a-rope-type")


def test_default_rope_parameters_matches_the_4_57_identity_rope() -> None:
    """The recreated initializer must produce the plain inverse frequencies."""
    import torch

    _compat = _load_compat()

    class _Config:
        rope_theta = 10000.0
        head_dim = 8
        partial_rotary_factor = 1.0
        hidden_size = 32
        num_attention_heads = 4

    inv_freq, scaling = _compat.default_rope_parameters(_Config())
    dim = 8
    expected = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    assert scaling == 1.0
    assert torch.allclose(inv_freq, expected)


def test_pad_token_id_of_preserves_none() -> None:
    """5.x removed the default; a config without the attr must read as None."""
    _compat = _load_compat()

    class _Without:
        pass

    class _With:
        pad_token_id = 7

    assert _compat.pad_token_id_of(_Without()) is None
    assert _compat.pad_token_id_of(_With()) == 7


@requires_runtime
def test_vendored_package_imports() -> None:
    """The whole vendored package imports under the installed Transformers."""
    import vendor.qwen_tts as qwen_tts

    assert hasattr(qwen_tts, "Qwen3TTSModel")
    assert hasattr(qwen_tts, "Qwen3TTSTokenizer")


@requires_runtime
def test_the_12hz_path_does_not_need_the_25hz_tokenizer_dependencies() -> None:
    """The CustomVoice model uses the 12 Hz tokenizer, so importing the package
    must not require torchaudio / sox / einops -- the 25 Hz tokenizer's
    dependencies. Those belong to the voice-clone path and are imported lazily."""
    import importlib

    import vendor.qwen_tts  # noqa: F401  (importing it must already have succeeded)

    # The 12 Hz names are eager; the 25 Hz ones resolve on access.
    core = importlib.import_module("vendor.qwen_tts.core")
    assert core.Qwen3TTSTokenizerV2Config is not None
    assert core.Qwen3TTSTokenizerV2Model is not None

    # `_register_tokenizers` must not raise when the 25 Hz deps are absent.
    from vendor.qwen_tts.inference.qwen3_tts_tokenizer import _register_tokenizers

    _register_tokenizers()


@requires_runtime
def test_model_config_builds_and_exposes_speakers_and_languages() -> None:
    """The config builds, and the speaker/language lists the node's dropdowns use
    are available from it."""
    from vendor.qwen_tts.core.models import Qwen3TTSConfig

    config = Qwen3TTSConfig(
        tts_model_type="custom_voice",
        talker_config={
            "spk_id": {"vivian": 3065, "ryan": 3061},
            "codec_language_id": {"chinese": 2055, "english": 2050},
        },
    )
    assert config.tts_model_type == "custom_voice"
    assert set(config.talker_config.spk_id) == {"vivian", "ryan"}
    assert set(config.talker_config.codec_language_id) == {"chinese", "english"}


@requires_runtime
def test_model_constructs_under_transformers_5() -> None:
    """The strongest check: the full model builds, which exercises the shim's
    RoPE initializer, mask builders and padding-id handling at construction."""
    from vendor.qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration

    config = Qwen3TTSConfig(
        tts_model_type="custom_voice",
        talker_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 16,
            "text_vocab_size": 128,
            "vocab_size": 64,
            "spk_id": {"vivian": 3065},
            "codec_language_id": {"chinese": 2055},
        },
    )
    model = Qwen3TTSForConditionalGeneration(config)
    assert model is not None
