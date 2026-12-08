"""Qwen3 TTS - Custom Voice: text + speaker + style instruction -> a waveform."""

from typing import Literal

import numpy as np
import torch

from invokeai.invocation_api import (
    BaseInvocation,
    BaseInvocationOutput,
    Bottleneck,
    Classification,
    InputField,
    OutputField,
    UIComponent,
    invocation,
    invocation_output,
)
from invokeai.app.services.shared.invocation_context import InvocationContext

from .audio_field import AudioField
from ..utils import qwen_cache

# The speakers and languages the CustomVoice model ships with. Kept as literals so
# the workflow editor renders dropdowns; the model validates them again on load.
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
    "Beijing_Dialect",
    "Sichuan_Dialect",
]

QWEN3_TTS_DTYPES = Literal["bfloat16", "float16", "float32"]
QWEN3_TTS_ATTENTION = Literal["flash_attention_2", "sdpa", "eager"]
QWEN3_TTS_DEVICES = Literal["cpu", "cuda:0", "cuda:1", "cuda:2", "cuda:3"]


@invocation_output("qwen3_tts_custom_voice_output")
class Qwen3TTSCustomVoiceOutput(BaseInvocationOutput):
    """A synthesized waveform, and the rate it was sampled at."""

    audio: AudioField = OutputField(description="The synthesized waveform (24 kHz mono).")
    sample_rate: int = OutputField(description="Sample rate of the waveform, in Hz.")


@invocation(
    "qwen3_tts_custom_voice",
    title="Qwen3 TTS - Custom Voice",
    tags=["tts", "audio", "qwen", "text-to-speech"],
    category="audio",
    version="1.0.0",
    classification=Classification.Prototype,
    bottleneck=Bottleneck.GPU,
)
class Qwen3TTSCustomVoiceInvocation(BaseInvocation):
    """Synthesizes speech with Qwen3-TTS-12Hz-CustomVoice.

    Takes the text to speak, one of the model's nine premium voices, and an
    optional natural-language style instruction, and returns a 24 kHz mono
    waveform. Feed the waveform to "Encode Audio Latents - LTX-2" to condition an
    LTX-2 generation on it.

    The 0.6B checkpoint is the default: it packages the same nine voices as the
    1.7B and is roughly three times faster.
    """

    text: str = InputField(
        description="The text to synthesize.",
        ui_component=UIComponent.Textarea,
    )
    speaker: QWEN3_TTS_SPEAKERS = InputField(
        default="Vivian",
        description="The voice to speak with.",
    )
    language: QWEN3_TTS_LANGUAGES = InputField(
        default="Auto",
        description="The language of the text. 'Auto' lets the model decide.",
    )
    instruct: str = InputField(
        default="",
        description="Optional natural-language style instruction, e.g. 'speak angrily'. "
        "Leave empty for the voice's default delivery.",
        ui_component=UIComponent.Textarea,
    )
    model_path: str = InputField(
        default="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        description="A Hugging Face repo id or a local directory holding the model. "
        "The 0.6B CustomVoice model is the default: it has the same nine voices as the 1.7B "
        "but is roughly three times faster. Use 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice' for "
        "higher quality at a higher cost.",
    )
    model_dir: str = InputField(
        default="",
        description="Directory to download the model into when 'model_path' is a repo id. "
        "Leave empty for InvokeAI's models folder (<models_path>/qwen3-tts). "
        "Ignored when 'model_path' is a local directory.",
    )
    dtype: QWEN3_TTS_DTYPES = InputField(
        default="bfloat16",
        description="Precision to load the model in. bfloat16 is recommended on GPU; "
        "CPU always loads in float32 (bfloat16 sampling is unsupported there).",
    )
    device: QWEN3_TTS_DEVICES = InputField(
        default="cpu",
        description="Where to run the model. 'cpu' uses no VRAM, so the TTS model does not "
        "compete with the generation models; it is slower. Pick a 'cuda:N' device to run on "
        "a GPU instead.",
    )
    attn_implementation: QWEN3_TTS_ATTENTION = InputField(
        default="flash_attention_2",
        description="Attention backend. Falls back to 'sdpa' when flash-attn is not installed.",
    )
    do_sample: bool = InputField(default=True, description="Sample rather than take the argmax.")
    temperature: float = InputField(default=0.9, gt=0, description="Sampling temperature.")
    top_p: float = InputField(default=1.0, gt=0, le=1.0, description="Nucleus sampling probability.")
    top_k: int = InputField(default=50, ge=0, description="Top-k sampling; 0 disables it.")
    repetition_penalty: float = InputField(default=1.05, gt=0, description="Penalty for repeated tokens.")
    max_new_tokens: int = InputField(default=8192, ge=1, description="Maximum number of codec tokens to generate.")
    non_streaming_mode: bool = InputField(
        default=True,
        description="Use non-streaming text input. Leave on for one-shot synthesis.",
    )
    seed: int = InputField(
        default=0,
        ge=0,
        description="Randomness seed. 0 uses a fresh random seed each run.",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> Qwen3TTSCustomVoiceOutput:
        if not self.text.strip():
            raise ValueError("The text to synthesize is empty.")

        model = qwen_cache.load_model(
            self.model_path,
            dtype=self.dtype,
            attn_implementation=self.attn_implementation,
            device=self.device,
            model_dir=self.model_dir or None,
        )

        if self.seed:
            torch.manual_seed(self.seed)

        context.util.signal_progress("Synthesizing speech with Qwen3-TTS")
        wavs, sample_rate = model.generate_custom_voice(
            text=self.text,
            speaker=self.speaker,
            language=self.language,
            instruct=self.instruct or None,
            do_sample=self.do_sample,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            max_new_tokens=self.max_new_tokens,
            non_streaming_mode=self.non_streaming_mode,
        )

        # `generate_custom_voice` returns a list of 1-D float arrays; the encode
        # node takes a (channels, samples) tensor.
        waveform = np.asarray(wavs[0], dtype=np.float32)
        if waveform.ndim == 1:
            waveform = waveform[np.newaxis, :]
        tensor = torch.from_numpy(waveform)

        return Qwen3TTSCustomVoiceOutput(
            audio=AudioField(tensor_name=context.tensors.save(tensor=tensor), sample_rate=int(sample_rate)),
            sample_rate=int(sample_rate),
        )
