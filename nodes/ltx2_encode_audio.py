"""Encode Audio Latents - LTX-2: a waveform -> LTX-2 audio conditioning latents."""

import torch

from invokeai.app.invocations.fields import (
    FieldDescriptions,
    Input,
    LTX2AudioConditioningField,
)
from invokeai.app.invocations.model import LTX2VocoderField, VAEField
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.ltx2.audio_conditioning import encode_audio_latents
from invokeai.backend.ltx2.constants import (
    LTX2_AUDIO_LATENTS_PER_SECOND,
    LTX2_DEFAULT_FPS,
    LTX2_NUM_FRAMES_MAX,
)
from invokeai.backend.ltx2.packing import audio_latent_count, snap_num_frames_down
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.util.vae_working_memory import estimate_audio_working_memory_ltx2
from invokeai.invocation_api import (
    BaseInvocation,
    BaseInvocationOutput,
    Classification,
    InputField,
    OutputField,
    invocation,
    invocation_output,
)

from .audio_field import AudioField

# `LTX2AudioConditioningField.source_video_name` names the clip a soundtrack was
# taken from, so it can be muxed back. A synthesized waveform has no source clip;
# this sentinel says so explicitly rather than leaving the field empty.
TTS_SOURCE_SENTINEL = "tts"


@invocation_output("ltx2_encode_audio_output")
class LTX2EncodeAudioOutput(BaseInvocationOutput):
    """A soundtrack to generate a picture for, and the clip length it implies."""

    audio_conditioning: LTX2AudioConditioningField = OutputField(
        description=FieldDescriptions.ltx2_audio_conditioning, title="Audio Conditioning"
    )
    num_frames: int = OutputField(description="Frames the soundtrack covers, snapped down to 8n + 1.")
    fps: float = OutputField(description="The frame rate that count was derived at.")


@invocation(
    "ltx2_encode_audio",
    title="Encode Audio Latents - LTX-2",
    tags=["ltx", "ltx2", "audio", "conditioning", "tts"],
    category="conditioning",
    version="1.0.0",
    classification=Classification.Prototype,
)
class LTX2EncodeAudioInvocation(BaseInvocation):
    """Encodes a waveform so LTX-2 can generate a picture for it.

    The mirror of "Audio Conditioning - LTX-2", which reads a soundtrack out of a
    clip: this takes a waveform directly -- for example the output of the Qwen3
    TTS node -- and runs it through the same encode.

    The waveform's own length decides the generation's. Audio is encoded at 25
    latents per second and the resulting frame count is snapped *down* to the
    VAE's 8n + 1 grid, so a generation is never asked to cover more picture than
    there is sound for; the remainder is dropped.
    """

    audio: AudioField = InputField(description="The waveform to condition the generation on.")
    audio_vae: VAEField = InputField(
        description=FieldDescriptions.ltx2_audio_vae, input=Input.Connection, title="Audio VAE"
    )
    vocoder: LTX2VocoderField = InputField(
        # The vocoder is here for its analysis filters, not to synthesise anything: the log-mel
        # transform the audio VAE encodes from ships as buffers on the vocoder and nowhere else.
        description="The vocoder, whose checkpoint carries the log-mel filters the VAE encodes from.",
        input=Input.Connection,
        title="Vocoder",
    )
    fps: float = InputField(
        default=LTX2_DEFAULT_FPS,
        ge=1,
        le=120,
        description="Frame rate to convert the waveform's duration into a frame count.",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> LTX2EncodeAudioOutput:
        waveform = context.tensors.load(self.audio.tensor_name)
        if waveform.ndim != 2:
            raise ValueError(
                f"The waveform is {tuple(waveform.shape)}; expected a (channels, samples) tensor."
            )
        sample_rate = int(self.audio.sample_rate)

        audio_vae_info = context.models.load(self.audio_vae.vae)
        if audio_vae_info.config.base is not BaseModelType.LTX2:
            raise ValueError(f"Expected an LTX-2 audio VAE; got a {audio_vae_info.config.base.value} one.")
        vocoder_info = context.models.load(self.vocoder.vocoder)

        # The waveform's own length is the only thing bounding this encode -- the STFT, the mel and
        # the VAE forward all run untiled over the whole signal -- so it is capped before any of
        # them, at the longest generation the model will make.
        seconds_cap = snap_num_frames_down(LTX2_NUM_FRAMES_MAX) / self.fps
        if waveform.shape[1] > seconds_cap * sample_rate:
            waveform = waveform[:, : int(seconds_cap * sample_rate)]

        # The same shape as the decode's estimate, which is fitted per audio latent: the encode runs
        # the same three stages backwards over the same signal.
        working_memory = estimate_audio_working_memory_ltx2(
            int(waveform.shape[1] / sample_rate * LTX2_AUDIO_LATENTS_PER_SECOND)
        )
        context.util.signal_progress("Encoding the waveform for LTX-2 conditioning")
        with (
            audio_vae_info.model_on_device(working_mem_bytes=working_memory) as (_, audio_vae),
            vocoder_info.model_on_device() as (_, vocoder),
        ):
            latents = encode_audio_latents(
                audio_vae, vocoder, waveform.to(dtype=torch.float32), sample_rate=sample_rate
            )

        encoded = int(latents.shape[1])
        seconds = encoded / LTX2_AUDIO_LATENTS_PER_SECOND
        num_frames = snap_num_frames_down(int(seconds * self.fps))

        if num_frames < 1 + 8:
            raise ValueError(
                f"The waveform is {seconds:.2f}s long, which is under one frame group at "
                f"{self.fps:g} fps. Use a longer clip."
            )

        # Trimmed to the count the reported frame span covers. The frame count was snapped *down*,
        # so it spans slightly less than the waveform, and the denoise sizes the audio stream from
        # it -- `audio_latent_count` is the same function `build_denoise_state` uses, so the two
        # agree by construction rather than by coincidence.
        num_audio_latents = audio_latent_count(num_frames, self.fps)
        if num_audio_latents > encoded:
            raise ValueError(
                f"The waveform encoded to {encoded} audio latents but {num_frames} frames at "
                f"{self.fps:g} fps need {num_audio_latents}. Use a longer clip."
            )
        latents = latents[:, :num_audio_latents]

        return LTX2EncodeAudioOutput(
            audio_conditioning=LTX2AudioConditioningField(
                latents_name=context.tensors.save(tensor=latents),
                num_audio_latents=num_audio_latents,
                num_frames=num_frames,
                fps=self.fps,
                source_video_name=TTS_SOURCE_SENTINEL,
            ),
            num_frames=num_frames,
            fps=self.fps,
        )
