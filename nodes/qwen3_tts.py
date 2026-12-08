"""Qwen3 TTS: text (+ voice selection) -> a waveform, via ``audiocpp_cli``.

One node per TTS *family*: the ``model`` dropdown selects one of the family's
models, and the model's variant (CustomVoice, Base or VoiceDesign) decides which
of the voice-selection inputs apply. The synthesis itself is done by the
``audiocpp_cli`` binary from audio.cpp, not by Python -- see ``utils/audiocpp.py``.
"""

from pathlib import Path
from typing import Literal

import torch

from invokeai.invocation_api import (
    BaseInvocation,
    BaseInvocationOutput,
    Classification,
    InputField,
    OutputField,
    UIComponent,
    invocation,
    invocation_output,
)
from invokeai.app.services.shared.invocation_context import InvocationContext

from .audio_field import AudioField
from ..utils import audiocpp

# The family's runnable models, as declared in the bundle's
# `model_specs/qwen3_tts.json`. Kept as a Literal so the workflow editor renders
# a dropdown; `audiocpp` reads the same spec at run time to resolve the package's
# path and variant.
#
# `qwen3_tts_0_6b_base_speech_decoder_rk3588` is deliberately absent: it is an
# NPU speech-decoder *component* pair (`.rknn` files, no `config.json`), not a
# model the CLI can run as a `qwen3_tts` synthesis.
QWEN3_TTS_MODELS = Literal[
    "qwen3_tts_0_6b_customvoice_q8_0",
    "qwen3_tts_0_6b_customvoice_bf16",
    "qwen3_tts_0_6b_customvoice_safetensors",
    "qwen3_tts_1_7b_customvoice_q8_0",
    "qwen3_tts_1_7b_customvoice_bf16",
    "qwen3_tts_0_6b_base_q8_0",
    "qwen3_tts_0_6b_base_bf16",
    "qwen3_tts_1_7b_base_q8_0",
    "qwen3_tts_1_7b_base_bf16",
    "qwen3_tts_1_7b_base_orig",
    "qwen3_tts_1_7b_base_safetensors",
    "qwen3_tts_1_7b_voicedesign_q8_0",
    "qwen3_tts_1_7b_voicedesign_bf16",
]

# The nine packaged CustomVoice speakers. The model validates them again on load.
QWEN3_TTS_SPEAKERS = Literal[
    "Vivian",
    "Serena",
    "Uncle_Fu",
    "Ryan",
    "Aiden",
    "Ono_Anna",
    "Sohee",
    "Eric",
    "Dylan",
]

# The languages the family supports, as the node's dropdown spells them. The
# mapping to the CLI's language codes lives in `audiocpp.LANGUAGE_CODES`.
QWEN3_TTS_LANGUAGES = Literal[
    "Auto",
    "Chinese",
    "English",
    "German",
    "Italian",
    "Portuguese",
    "Spanish",
    "Japanese",
    "Korean",
    "French",
    "Russian",
]

# The node's backend dropdown. `gpu` maps to the CLI's Vulkan backend; see
# `audiocpp.BACKEND_ARGS` for why it is Vulkan rather than CUDA.
QWEN3_TTS_BACKENDS = Literal["cpu", "gpu"]


@invocation_output("qwen3_tts_output")
class Qwen3TTSOutput(BaseInvocationOutput):
    """A synthesized waveform, and the rate it was sampled at."""

    audio: AudioField = OutputField(description="The synthesized waveform (24 kHz mono).")
    sample_rate: int = OutputField(description="Sample rate of the waveform, in Hz.")


@invocation(
    "qwen3_tts",
    title="Qwen3 TTS",
    tags=["tts", "audio", "qwen", "text-to-speech", "voice-clone"],
    category="audio",
    version="1.0.0",
    classification=Classification.Prototype,
)
class Qwen3TTSInvocation(BaseInvocation):
    """Synthesizes speech with Qwen3-TTS, through the `audiocpp_cli` binary.

    The `model` dropdown picks the checkpoint; its variant decides which of the
    voice inputs below apply:

    - **CustomVoice** (`*_customvoice_*`) — a packaged voice: set `speaker`, and
      optionally `instruct` for a style. `voice_ref` is ignored.
    - **Base** (`*_base_*`) — voice cloning: set `voice_ref` to a reference WAV,
      plus `reference_text` with its transcript (or enable `x_vector_only_mode`
      to clone without a transcript). `speaker` is ignored.
    - **VoiceDesign** (`*_voicedesign_*`) — describe the voice in `instruct`,
      e.g. "A warm adult narrator". `speaker` and `voice_ref` are ignored.

    Returns a 24 kHz mono waveform. Feed it to "Encode Audio Latents - LTX-2" to
    condition an LTX-2 generation on it.

    The model weights are downloaded on first use into the pack's `bin/models/`
    directory; the `audiocpp_cli` binary is downloaded when the pack is imported.
    """

    text: str = InputField(
        description="The text to synthesize.",
        ui_component=UIComponent.Textarea,
    )
    model: QWEN3_TTS_MODELS = InputField(
        default="qwen3_tts_0_6b_customvoice_q8_0",
        description="The Qwen3-TTS checkpoint to use. The variant in the name decides which "
        "voice inputs apply: 'customvoice' uses a packaged speaker, 'base' clones from a "
        "reference WAV, 'voicedesign' invents a voice from an instruction. The 0.6B Q8_0 "
        "CustomVoice is the default: same nine voices as the 1.7B, roughly three times faster.",
    )
    backend: QWEN3_TTS_BACKENDS = InputField(
        default="cpu",
        description="Where to run the model. 'cpu' uses no VRAM, so the TTS model does not "
        "compete with the generation models; it is slower. 'gpu' runs on the GPU through "
        "Vulkan.",
    )
    speaker: QWEN3_TTS_SPEAKERS = InputField(
        default="Vivian",
        description="The packaged voice to speak with. Used by 'customvoice' models only.",
    )
    language: QWEN3_TTS_LANGUAGES = InputField(
        default="Auto",
        description="The language of the text. 'Auto' lets the model decide.",
    )
    instruct: str = InputField(
        default="",
        description="A natural-language instruction. For 'customvoice' it is a style, e.g. "
        "'speak angrily'; for 'voicedesign' it is the voice description, e.g. 'A warm adult "
        "narrator'. Ignored by 'base' models.",
        ui_component=UIComponent.Textarea,
    )
    voice_ref: str = InputField(
        default="",
        description="Path to a reference WAV to clone, for 'base' models. Roughly 3 seconds "
        "of clean speech works best. Ignored by the other variants.",
    )
    reference_text: str = InputField(
        default="",
        description="Transcript of 'voice_ref'. Improves cloning quality; leave empty and "
        "enable 'x_vector_only_mode' to clone without one.",
        ui_component=UIComponent.Textarea,
    )
    x_vector_only_mode: bool = InputField(
        default=False,
        description="Clone from 'voice_ref' using only its speaker embedding, so no "
        "transcript is needed. Used by 'base' models only.",
    )
    do_sample: bool = InputField(default=True, description="Sample rather than take the argmax.")
    temperature: float = InputField(default=0.9, gt=0, description="Sampling temperature.")
    top_p: float = InputField(default=1.0, gt=0, le=1.0, description="Nucleus sampling probability.")
    top_k: int = InputField(default=50, ge=0, description="Top-k sampling; 0 disables it.")
    repetition_penalty: float = InputField(default=1.05, gt=0, description="Penalty for repeated tokens.")
    max_tokens: int = InputField(
        default=2048,
        ge=1,
        description="Maximum number of codec frames to generate per text chunk.",
    )
    seed: int = InputField(
        default=0,
        ge=0,
        description="Randomness seed. 0 uses a fresh random seed each run.",
    )

    def invoke(self, context: InvocationContext) -> Qwen3TTSOutput:
        if not self.text.strip():
            raise ValueError("The text to synthesize is empty.")

        variant = audiocpp.variant_of_package(self.model)
        if variant == audiocpp.VARIANT_BASE and not self.voice_ref.strip():
            raise ValueError("A 'base' model needs a reference WAV in 'voice_ref'.")

        context.util.signal_progress("Synthesizing speech with Qwen3-TTS")

        waveform, sample_rate = audiocpp.synthesize(
            package_id=self.model,
            backend=self.backend,
            text=self.text,
            speaker=self.speaker,
            instruct=self.instruct or None,
            language=audiocpp.LANGUAGE_CODES[self.language],
            voice_ref=Path(self.voice_ref) if self.voice_ref.strip() else None,
            reference_text=self.reference_text or None,
            x_vector_only_mode=self.x_vector_only_mode,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            do_sample=self.do_sample,
            seed=self.seed,
        )

        # `synthesize` returns a (channels, samples) float32 array, which is what
        # the encode node takes.
        tensor = torch.from_numpy(waveform)
        return Qwen3TTSOutput(
            audio=AudioField(tensor_name=context.tensors.save(tensor=tensor), sample_rate=int(sample_rate)),
            sample_rate=int(sample_rate),
        )
