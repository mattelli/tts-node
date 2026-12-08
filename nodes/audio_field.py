"""The waveform handoff type for the TTS node pack.

InvokeAI has no audio primitive field: audio exists only as packed latents,
video tracks, or managed files. So the TTS node passes its waveform to the
encode node through a tensor in the tensor store, plus the sample rate it was
produced at (which no tensor shape encodes).
"""

from pydantic import BaseModel, Field


class AudioField(BaseModel):
    """A waveform held in the tensor store, with the rate it was sampled at.

    ``tensor_name`` names a saved ``(channels, samples)`` float PCM tensor in
    [-1, 1]; ``sample_rate`` is the rate it was sampled at.
    """

    tensor_name: str = Field(description="Name of the saved (channels, samples) float PCM tensor.")
    sample_rate: int = Field(description="Sample rate of the waveform, in Hz.")
