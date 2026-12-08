"""Tests for the Encode Audio Latents - LTX-2 node.

.. important::
   This test imports ``invokeai`` (the node subclasses ``BaseInvocation``), so it
   must run **inside the InvokeAI environment**. Elsewhere it skips itself.

The audio VAE and vocoder are stubbed, so no weights or GPU are needed even there.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

requires_invokeai = pytest.mark.skipif(
    importlib.util.find_spec("invokeai") is None,
    reason="not in the InvokeAI environment (invokeai is not installed)",
)

if importlib.util.find_spec("invokeai") is not None:
    from invokeai.app.invocations.model import LTX2VocoderField, ModelIdentifierField, VAEField
    from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
else:  # pragma: no cover - only reached outside the InvokeAI environment

    class BaseModelType:  # type: ignore[no-redef]
        LTX2 = "ltx2"
        StableDiffusion1 = "sd1"

    LTX2VocoderField = VAEField = ModelIdentifierField = ModelFormat = ModelType = None  # type: ignore[assignment]


def _identifier(key: str) -> "ModelIdentifierField":
    """A model identifier the node's VAEField / LTX2VocoderField accept."""
    return ModelIdentifierField(
        key=key, hash="hash", name=key, base=BaseModelType.LTX2, type=ModelType.VAE, format=ModelFormat.Diffusers
    )

# The audio stream's geometry, from the released LTX-2 constants.
LATENTS_PER_SECOND = 25
MEL_BINS = 16
CHANNELS = 8
PACKED_WIDTH = CHANNELS * MEL_BINS  # 128


@requires_invokeai
def test_the_node_registers_with_a_unique_type() -> None:
    from invokeai.app.invocations.baseinvocation import InvocationRegistry

    from tts_node_pack.nodes.ltx2_encode_audio import LTX2EncodeAudioInvocation

    assert LTX2EncodeAudioInvocation.get_type() == "ltx2_encode_audio"
    assert InvocationRegistry.get_invocation_for_type("ltx2_encode_audio") is LTX2EncodeAudioInvocation


def _packed_latents(num_latents: int) -> torch.Tensor:
    """A packed, normalized audio latent tensor of the released shape (1, L, 128)."""
    return torch.zeros(1, num_latents, PACKED_WIDTH, dtype=torch.float32)


@requires_invokeai
def test_the_node_encodes_a_waveform_into_an_audio_conditioning_field(monkeypatch: pytest.MonkeyPatch) -> None:
    """The waveform is encoded, the frame count snapped down to 8n+1, and the
    result wrapped in an LTX2AudioConditioningField the denoise node accepts."""
    from tts_node_pack.nodes import ltx2_encode_audio as node_module
    from tts_node_pack.nodes.audio_field import AudioField
    from tts_node_pack.nodes.ltx2_encode_audio import LTX2EncodeAudioInvocation

    # 2 seconds of audio -> 50 latents at 25/s.
    num_latents = 50
    monkeypatch.setattr(
        node_module,
        "encode_audio_latents",
        lambda *a, **k: _packed_latents(num_latents),
    )

    saved: dict[str, torch.Tensor] = {}

    class _Tensors:
        def load(self, name: str) -> torch.Tensor:
            # 2 s of mono audio at 24 kHz.
            return torch.zeros(1, 2 * 24000, dtype=torch.float32)

        def save(self, tensor: torch.Tensor) -> str:
            saved["tensor"] = tensor
            return "audio_latents"

    class _Util:
        def signal_progress(self, *_a: object, **_k: object) -> None:
            pass

    @contextmanager
    def _model_on_device(*_a: object, **_k: object):
        yield None, SimpleNamespace()

    class _ModelInfo:
        config = SimpleNamespace(base=BaseModelType.LTX2)

        def model_on_device(self, *_a: object, **_k: object):
            return _model_on_device()

    class _Models:
        def load(self, _identifier: object) -> _ModelInfo:
            return _ModelInfo()

    context = type("Ctx", (), {"tensors": _Tensors(), "util": _Util(), "models": _Models()})()

    node = LTX2EncodeAudioInvocation(
        id="enc",
        audio=AudioField(tensor_name="waveform", sample_rate=24000),
        audio_vae=VAEField(vae=_identifier("audio_vae")),
        vocoder=LTX2VocoderField(vocoder=_identifier("vocoder")),
        fps=24.0,
    )
    output = node.invoke(context)

    # 50 latents at 25/s is 2 s; at 24 fps that is 48 frames, snapped down to 8n+1 -> 41.
    assert output.num_frames == 41
    assert output.fps == 24.0
    assert output.audio_conditioning.num_frames == 41
    assert output.audio_conditioning.fps == 24.0
    assert output.audio_conditioning.source_video_name == "tts"
    # audio_latent_count(41, 24) = round(41/24*25) = round(42.7) = 43
    assert output.audio_conditioning.num_audio_latents == 43
    assert saved["tensor"].shape == (1, 43, PACKED_WIDTH)


@requires_invokeai
def test_a_too_short_waveform_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under one frame group there is no valid 8n+1 count, so the node must say so."""
    from tts_node_pack.nodes import ltx2_encode_audio as node_module
    from tts_node_pack.nodes.audio_field import AudioField
    from tts_node_pack.nodes.ltx2_encode_audio import LTX2EncodeAudioInvocation

    # 0.2 s -> 5 latents, under the 9-frame minimum at 24 fps.
    monkeypatch.setattr(node_module, "encode_audio_latents", lambda *a, **k: _packed_latents(5))

    class _Tensors:
        def load(self, name: str) -> torch.Tensor:
            return torch.zeros(1, 4800, dtype=torch.float32)

        def save(self, tensor: torch.Tensor) -> str:
            return "audio_latents"

    class _Util:
        def signal_progress(self, *_a: object, **_k: object) -> None:
            pass

    @contextmanager
    def _model_on_device(*_a: object, **_k: object):
        yield None, SimpleNamespace()

    class _ModelInfo:
        config = SimpleNamespace(base=BaseModelType.LTX2)

        def model_on_device(self, *_a: object, **_k: object):
            return _model_on_device()

    class _Models:
        def load(self, _identifier: object) -> _ModelInfo:
            return _ModelInfo()

    context = type("Ctx", (), {"tensors": _Tensors(), "util": _Util(), "models": _Models()})()

    node = LTX2EncodeAudioInvocation(
        id="enc",
        audio=AudioField(tensor_name="waveform", sample_rate=24000),
        audio_vae=VAEField(vae=_identifier("audio_vae")),
        vocoder=LTX2VocoderField(vocoder=_identifier("vocoder")),
        fps=24.0,
    )
    with pytest.raises(ValueError, match="under one frame group"):
        node.invoke(context)


@requires_invokeai
def test_a_non_ltx2_audio_vae_is_refused() -> None:
    from tts_node_pack.nodes.audio_field import AudioField
    from tts_node_pack.nodes.ltx2_encode_audio import LTX2EncodeAudioInvocation

    class _Tensors:
        def load(self, name: str) -> torch.Tensor:
            return torch.zeros(1, 24000, dtype=torch.float32)

    class _ModelInfo:
        config = SimpleNamespace(base=BaseModelType.StableDiffusion1)

    class _Models:
        def load(self, _identifier: object) -> _ModelInfo:
            return _ModelInfo()

    context = type("Ctx", (), {"tensors": _Tensors(), "models": _Models()})()

    node = LTX2EncodeAudioInvocation(
        id="enc",
        audio=AudioField(tensor_name="waveform", sample_rate=24000),
        audio_vae=VAEField(vae=_identifier("audio_vae")),
        vocoder=LTX2VocoderField(vocoder=_identifier("vocoder")),
    )
    with pytest.raises(ValueError, match="Expected an LTX-2 audio VAE"):
        node.invoke(context)
