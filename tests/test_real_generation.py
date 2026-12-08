"""Real generation smoke test: load the model and synthesize speech.

This is the check the earlier tasks were missing -- they verified construction,
not inference, which is where the attention bug hid.

It is slow (loads a 1.7B model) and needs a GPU and the model weights, so it is
opt-in: set ``TTS_NODE_REAL_GENERATION=1`` to run it.

    TTS_NODE_REAL_GENERATION=1 /path/to/Invoke/.venv/bin/python -m pytest \
        tests/test_real_generation.py -v -s
"""

from __future__ import annotations

import importlib.util
import os

import pytest

requires_invokeai = pytest.mark.skipif(
    importlib.util.find_spec("invokeai") is None,
    reason="not in the InvokeAI environment (invokeai is not installed)",
)

requires_opt_in = pytest.mark.skipif(
    os.environ.get("TTS_NODE_REAL_GENERATION") != "1",
    reason="opt-in: set TTS_NODE_REAL_GENERATION=1 (loads the 1.7B model)",
)


@requires_invokeai
@requires_opt_in
def test_the_model_synthesizes_audio() -> None:
    """A real end-to-end synthesis: the model loads and returns 24 kHz audio.

    This exercises the talker's attention, which is where the Transformers-5
    runtime bug surfaced (``Expected key.size(1) == value.size(1)``).
    """
    import numpy as np

    from vendor.qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device_map="cuda:0",
        dtype="bfloat16",
        attn_implementation="sdpa",
    )

    wavs, sample_rate = model.generate_custom_voice(
        text="Hello, this is a test of the text to speech node.",
        speaker="Vivian",
        language="English",
        instruct="Speak calmly.",
        max_new_tokens=512,
    )

    assert sample_rate == 24000, f"expected 24 kHz, got {sample_rate}"
    assert len(wavs) == 1
    audio = np.asarray(wavs[0], dtype=np.float32)
    assert audio.ndim == 1
    assert audio.size > 0, "the model returned no audio"
    # Not silence: a real synthesis has energy.
    assert float(np.abs(audio).max()) > 0.0, "the model returned silence"
    print(f"\nSynthesized {audio.size} samples at {sample_rate} Hz "
          f"({audio.size / sample_rate:.2f}s), peak {float(np.abs(audio).max()):.3f}")
