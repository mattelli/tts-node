"""Tests for the Qwen3 TTS node.

.. important::
   This test imports ``invokeai`` (the node subclasses ``BaseInvocation``), so it
   must run **inside the InvokeAI environment**. Elsewhere it skips itself.

The ``audiocpp_cli`` backend is stubbed, so no binary, weights or GPU are needed
even there.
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

    from tts_node_pack.nodes.qwen3_tts import Qwen3TTSInvocation

    assert Qwen3TTSInvocation.get_type() == "qwen3_tts"
    assert InvocationRegistry.get_invocation_for_type("qwen3_tts") is Qwen3TTSInvocation


@requires_invokeai
def test_the_old_custom_voice_type_is_gone() -> None:
    """Task 10 renames the node; the old type id must no longer resolve."""
    from invokeai.app.invocations.baseinvocation import InvocationRegistry

    assert InvocationRegistry.get_invocation_for_type("qwen3_tts_custom_voice") is None


@requires_invokeai
def test_speakers_and_languages_are_the_models_own() -> None:
    """The dropdowns must offer exactly the model's nine voices and its languages."""
    from typing import get_args

    from tts_node_pack.nodes.qwen3_tts import QWEN3_TTS_LANGUAGES, QWEN3_TTS_SPEAKERS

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
    assert {
        "chinese",
        "english",
        "japanese",
        "korean",
        "german",
        "french",
        "russian",
        "portuguese",
        "spanish",
        "italian",
        "auto",
    } <= languages


@requires_invokeai
def test_every_dropdown_model_is_a_known_family_package() -> None:
    """The dropdown must only offer packages the family spec actually declares."""
    from typing import get_args

    from tts_node_pack.nodes.qwen3_tts import QWEN3_TTS_MODELS
    from tts_node_pack.utils import audiocpp

    declared = {package["id"] for package in audiocpp.family_packages()}
    assert set(get_args(QWEN3_TTS_MODELS)) <= declared


@requires_invokeai
def test_the_npu_decoder_component_is_not_offered() -> None:
    """The rk3588 package is a decoder component, not a runnable synthesis model."""
    from typing import get_args

    from tts_node_pack.nodes.qwen3_tts import QWEN3_TTS_MODELS

    assert "qwen3_tts_0_6b_base_speech_decoder_rk3588" not in set(get_args(QWEN3_TTS_MODELS))


@requires_invokeai
def test_the_backend_dropdown_is_cpu_and_gpu_only() -> None:
    from typing import get_args

    from tts_node_pack.nodes.qwen3_tts import QWEN3_TTS_BACKENDS

    assert set(get_args(QWEN3_TTS_BACKENDS)) == {"cpu", "gpu"}


class _RecordingSynthesize:
    """Stands in for ``audiocpp.synthesize`` and records its keyword arguments."""

    def __init__(self, samples: int = 2400, sample_rate: int = 24000) -> None:
        self.samples = samples
        self.sample_rate = sample_rate
        self.calls: list[dict] = []

    def __call__(self, **kwargs: object) -> tuple[np.ndarray, int]:
        self.calls.append(kwargs)
        return np.zeros((1, self.samples), dtype=np.float32), self.sample_rate


def _context() -> object:
    """A minimal InvocationContext stand-in: a tensor store and a progress sink."""

    class _Tensors:
        def __init__(self) -> None:
            self.saved: list[object] = []

        def save(self, tensor: object) -> str:
            self.saved.append(tensor)
            return "waveform"

    class _Util:
        def signal_progress(self, *_a: object, **_k: object) -> None:
            pass

    return type("Ctx", (), {"tensors": _Tensors(), "util": _Util()})()


@requires_invokeai
def test_the_node_saves_the_waveform_and_reports_the_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """`synthesize` returns (channels, samples); the node must save it as-is and
    report the sample rate the CLI produced."""
    import torch

    from tts_node_pack.nodes import qwen3_tts as node_module
    from tts_node_pack.nodes.qwen3_tts import Qwen3TTSInvocation

    stub = _RecordingSynthesize()
    monkeypatch.setattr(node_module.audiocpp, "synthesize", stub)

    context = _context()
    out = Qwen3TTSInvocation(id="tts", text="Hello there.").invoke(context)

    assert out.sample_rate == 24000
    assert out.audio.sample_rate == 24000
    assert out.audio.tensor_name == "waveform"
    saved = context.tensors.saved[0]  # type: ignore[attr-defined]
    assert isinstance(saved, torch.Tensor)
    assert tuple(saved.shape) == (1, 2400)


@requires_invokeai
def test_the_node_forwards_every_generation_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    from tts_node_pack.nodes import qwen3_tts as node_module
    from tts_node_pack.nodes.qwen3_tts import Qwen3TTSInvocation

    stub = _RecordingSynthesize()
    monkeypatch.setattr(node_module.audiocpp, "synthesize", stub)

    Qwen3TTSInvocation(
        id="tts",
        text="Hello.",
        model="qwen3_tts_0_6b_customvoice_q8_0",
        backend="gpu",
        speaker="Ryan",
        language="German",
        instruct="Speak angrily.",
        do_sample=False,
        temperature=0.7,
        top_p=0.9,
        top_k=20,
        repetition_penalty=1.1,
        max_tokens=512,
        seed=1234,
    ).invoke(_context())

    call = stub.calls[0]
    assert call["package_id"] == "qwen3_tts_0_6b_customvoice_q8_0"
    assert call["backend"] == "gpu"
    assert call["speaker"] == "Ryan"
    assert call["language"] == "de"  # the dropdown name is mapped to the CLI code
    assert call["instruct"] == "Speak angrily."
    assert call["do_sample"] is False
    assert call["temperature"] == 0.7
    assert call["top_p"] == 0.9
    assert call["top_k"] == 20
    assert call["repetition_penalty"] == 1.1
    assert call["max_tokens"] == 512
    assert call["seed"] == 1234


@requires_invokeai
def test_an_empty_instruction_is_passed_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from tts_node_pack.nodes import qwen3_tts as node_module
    from tts_node_pack.nodes.qwen3_tts import Qwen3TTSInvocation

    stub = _RecordingSynthesize()
    monkeypatch.setattr(node_module.audiocpp, "synthesize", stub)

    Qwen3TTSInvocation(id="tts", text="Hello.", instruct="").invoke(_context())
    assert stub.calls[0]["instruct"] is None


@requires_invokeai
def test_auto_language_maps_to_an_empty_code(monkeypatch: pytest.MonkeyPatch) -> None:
    from tts_node_pack.nodes import qwen3_tts as node_module
    from tts_node_pack.nodes.qwen3_tts import Qwen3TTSInvocation

    stub = _RecordingSynthesize()
    monkeypatch.setattr(node_module.audiocpp, "synthesize", stub)

    Qwen3TTSInvocation(id="tts", text="Hello.", language="Auto").invoke(_context())
    assert stub.calls[0]["language"] == ""


@requires_invokeai
def test_a_base_model_without_a_reference_wav_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from tts_node_pack.nodes import qwen3_tts as node_module
    from tts_node_pack.nodes.qwen3_tts import Qwen3TTSInvocation

    stub = _RecordingSynthesize()
    monkeypatch.setattr(node_module.audiocpp, "synthesize", stub)

    node = Qwen3TTSInvocation(id="tts", text="Hello.", model="qwen3_tts_0_6b_base_q8_0")
    with pytest.raises(ValueError, match="reference WAV"):
        node.invoke(_context())
    assert stub.calls == []


@requires_invokeai
def test_a_base_model_forwards_the_reference_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from tts_node_pack.nodes import qwen3_tts as node_module
    from tts_node_pack.nodes.qwen3_tts import Qwen3TTSInvocation

    stub = _RecordingSynthesize()
    monkeypatch.setattr(node_module.audiocpp, "synthesize", stub)

    Qwen3TTSInvocation(
        id="tts",
        text="Hello.",
        model="qwen3_tts_0_6b_base_q8_0",
        voice_ref="/tmp/ref.wav",
        reference_text="Some transcript.",
    ).invoke(_context())

    call = stub.calls[0]
    assert call["voice_ref"] == Path("/tmp/ref.wav")
    assert call["reference_text"] == "Some transcript."


@requires_invokeai
def test_empty_text_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from tts_node_pack.nodes import qwen3_tts as node_module
    from tts_node_pack.nodes.qwen3_tts import Qwen3TTSInvocation

    monkeypatch.setattr(node_module.audiocpp, "synthesize", _RecordingSynthesize())
    node = Qwen3TTSInvocation(id="tts", text="   ")
    with pytest.raises(ValueError, match="empty"):
        node.invoke(_context())
