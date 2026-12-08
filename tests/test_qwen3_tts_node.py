"""Tests for the Qwen3 TTS - Custom Voice node.

.. important::
   This test imports ``invokeai`` (the node subclasses ``BaseInvocation``), so it
   must run **inside the InvokeAI environment**. Elsewhere it skips itself.

The model is stubbed, so no weights or GPU are needed even there.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

requires_invokeai = pytest.mark.skipif(
    importlib.util.find_spec("invokeai") is None,
    reason="not in the InvokeAI environment (invokeai is not installed)",
)


@requires_invokeai
def test_the_node_registers_with_a_unique_type() -> None:
    from invokeai.app.invocations.baseinvocation import InvocationRegistry

    from tts_node_pack.nodes.qwen3_tts_custom_voice import Qwen3TTSCustomVoiceInvocation

    assert Qwen3TTSCustomVoiceInvocation.get_type() == "qwen3_tts_custom_voice"
    assert InvocationRegistry.get_invocation_for_type("qwen3_tts_custom_voice") is Qwen3TTSCustomVoiceInvocation


@requires_invokeai
def test_speakers_and_languages_are_the_models_own() -> None:
    """The dropdowns must offer exactly the model's nine voices and its languages."""
    from typing import get_args

    from tts_node_pack.nodes.qwen3_tts_custom_voice import (
        QWEN3_TTS_LANGUAGES,
        QWEN3_TTS_SPEAKERS,
    )

    speakers = {s.lower() for s in get_args(QWEN3_TTS_SPEAKERS)}
    assert speakers == {
        "vivian",
        "serena",
        "uncle_fu",
        "ryan",
        "aiden",
        "ono_anna",
        "sohee",
        "eric",
        "dylan",
    }

    languages = {lang.lower() for lang in get_args(QWEN3_TTS_LANGUAGES)}
    assert {"chinese", "english", "japanese", "korean", "german", "french", "russian", "portuguese", "spanish",
            "italian", "auto"} <= languages


class _StubModel:
    """Records the arguments it was called with and returns a fixed waveform."""

    def __init__(self, samples: int = 2400, sample_rate: int = 24000) -> None:
        self.samples = samples
        self.sample_rate = sample_rate
        self.calls: list[dict] = []

    def generate_custom_voice(self, **kwargs: object) -> tuple[list[np.ndarray], int]:
        self.calls.append(kwargs)
        return [np.zeros(self.samples, dtype=np.float32)], self.sample_rate


@requires_invokeai
def test_the_node_saves_a_channel_first_waveform_and_reports_the_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """`generate_custom_voice` returns a 1-D array; the encode node takes
    (channels, samples), so the node must add the channel axis."""
    import torch

    from tts_node_pack.nodes import qwen3_tts_custom_voice as node_module
    from tts_node_pack.nodes.qwen3_tts_custom_voice import Qwen3TTSCustomVoiceInvocation

    stub = _StubModel()
    monkeypatch.setattr(node_module.qwen_cache, "load_model", lambda *a, **k: stub)

    saved: dict[str, torch.Tensor] = {}

    class _Tensors:
        def save(self, tensor: torch.Tensor) -> str:
            saved["tensor"] = tensor
            return "waveform"

    class _Util:
        def signal_progress(self, *_a: object, **_k: object) -> None:
            pass

    context = type("Ctx", (), {"tensors": _Tensors(), "util": _Util()})()

    node = Qwen3TTSCustomVoiceInvocation(id="tts", text="Hello there.")
    output = node.invoke(context)

    assert output.audio.tensor_name == "waveform"
    assert output.sample_rate == 24000
    assert saved["tensor"].shape == (1, stub.samples)


@requires_invokeai
def test_the_node_forwards_every_generation_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    from tts_node_pack.nodes import qwen3_tts_custom_voice as node_module
    from tts_node_pack.nodes.qwen3_tts_custom_voice import Qwen3TTSCustomVoiceInvocation

    stub = _StubModel()
    monkeypatch.setattr(node_module.qwen_cache, "load_model", lambda *a, **k: stub)

    class _Tensors:
        def save(self, tensor: object) -> str:
            return "waveform"

    class _Util:
        def signal_progress(self, *_a: object, **_k: object) -> None:
            pass

    context = type("Ctx", (), {"tensors": _Tensors(), "util": _Util()})()

    node = Qwen3TTSCustomVoiceInvocation(
        id="tts",
        text="Hello there.",
        speaker="Ryan",
        language="English",
        instruct="Very happy.",
        temperature=0.5,
        top_p=0.8,
        top_k=10,
        repetition_penalty=1.2,
        max_new_tokens=256,
        do_sample=False,
        non_streaming_mode=False,
    )
    node.invoke(context)

    call = stub.calls[0]
    assert call["text"] == "Hello there."
    assert call["speaker"] == "Ryan"
    assert call["language"] == "English"
    assert call["instruct"] == "Very happy."
    assert call["temperature"] == 0.5
    assert call["top_p"] == 0.8
    assert call["top_k"] == 10
    assert call["repetition_penalty"] == 1.2
    assert call["max_new_tokens"] == 256
    assert call["do_sample"] is False
    assert call["non_streaming_mode"] is False


@requires_invokeai
def test_an_empty_instruction_is_passed_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model treats None and '' the same, but passing None keeps the intent
    explicit rather than relying on that."""
    from tts_node_pack.nodes import qwen3_tts_custom_voice as node_module
    from tts_node_pack.nodes.qwen3_tts_custom_voice import Qwen3TTSCustomVoiceInvocation

    stub = _StubModel()
    monkeypatch.setattr(node_module.qwen_cache, "load_model", lambda *a, **k: stub)

    class _Tensors:
        def save(self, tensor: object) -> str:
            return "waveform"

    class _Util:
        def signal_progress(self, *_a: object, **_k: object) -> None:
            pass

    context = type("Ctx", (), {"tensors": _Tensors(), "util": _Util()})()

    Qwen3TTSCustomVoiceInvocation(id="tts", text="Hello.", instruct="").invoke(context)
    assert stub.calls[0]["instruct"] is None


@requires_invokeai
def test_empty_text_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from tts_node_pack.nodes import qwen3_tts_custom_voice as node_module
    from tts_node_pack.nodes.qwen3_tts_custom_voice import Qwen3TTSCustomVoiceInvocation

    monkeypatch.setattr(node_module.qwen_cache, "load_model", lambda *a, **k: _StubModel())
    node = Qwen3TTSCustomVoiceInvocation(id="tts", text="   ")
    with pytest.raises(ValueError, match="empty"):
        node.invoke(type("Ctx", (), {})())
