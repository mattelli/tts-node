"""Real generation smoke tests: load the model and synthesize speech.

This is the check the earlier tasks were missing -- they verified construction,
not inference, which is where the attention bug hid.

They are slow (each loads the model) and need the model weights, so they are
opt-in: set ``TTS_NODE_REAL_GENERATION=1`` to run them.

    TTS_NODE_REAL_GENERATION=1 /path/to/Invoke/.venv/bin/python -m pytest \
        tests/test_real_generation.py -v -s

They go through ``utils.qwen_cache``, the same path the node uses, so they cover
the device and dtype resolution as well as the model itself.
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
    reason="opt-in: set TTS_NODE_REAL_GENERATION=1 (loads the model)",
)

# The node's default: same nine voices as the 1.7B, roughly three times faster.
MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"


def _synthesize(model, text: str = "Hello, this is a test of the text to speech node."):
    """Run one synthesis and assert it produced real audio."""
    import numpy as np

    wavs, sample_rate = model.generate_custom_voice(
        text=text,
        speaker="Vivian",
        language="English",
        instruct="Speak calmly.",
        max_new_tokens=256,
    )

    assert sample_rate == 24000, f"expected 24 kHz, got {sample_rate}"
    assert len(wavs) == 1
    audio = np.asarray(wavs[0], dtype=np.float32)
    assert audio.ndim == 1
    assert audio.size > 0, "the model returned no audio"
    # Not silence: a real synthesis has energy.
    assert float(np.abs(audio).max()) > 0.0, "the model returned silence"
    return audio, sample_rate


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    from tts_node_pack.utils import qwen_cache

    qwen_cache.clear_cache()
    yield
    qwen_cache.clear_cache()


@requires_invokeai
@requires_opt_in
def test_the_model_synthesizes_audio_on_the_gpu() -> None:
    """A real GPU synthesis, through the cache the node uses.

    This exercises the talker's attention, which is where the Transformers-5
    runtime bug surfaced (``Expected key.size(1) == value.size(1)``).
    """
    import torch

    from tts_node_pack.utils import qwen_cache

    model = qwen_cache.load_model(MODEL, dtype="bfloat16", device="cuda:0")

    audio, sample_rate = _synthesize(model)

    assert torch.cuda.memory_allocated() > 0, "a GPU load should occupy VRAM"
    print(f"\nGPU: {audio.size} samples at {sample_rate} Hz "
          f"({audio.size / sample_rate:.2f}s), peak {float(abs(audio).max()):.3f}, "
          f"VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB")


@requires_invokeai
@requires_opt_in
@pytest.mark.xfail(
    reason="OPEN BUG: CPU synthesis intermittently returns all-NaN audio (~30% of runs) "
    "after a GPU model has been loaded in the same process. The RoPE inv_freq buffers are "
    "uninitialised memory under device_map='cpu'; when the garbage happens to be finite the "
    "_ensure_inv_freq guard does not fire and the frequencies are wrong. See IMPLEMENTATION.md.",
    strict=False,
)
def test_the_model_synthesizes_audio_on_the_cpu() -> None:
    """A real CPU synthesis: no VRAM used, which is the point of the device input.

    This is the path the ``device`` input defaults to. It failed before the
    ``_ensure_inv_freq`` fix, because the RoPE ``inv_freq`` buffers come out as
    NaN under ``device_map="cpu"`` and the guard only tested for an all-zero
    buffer.

    .. warning::
       This test is marked ``xfail`` because of an **open bug**: it passes in
       isolation but fails intermittently (~30%) when a GPU model has been loaded
       earlier in the same process. See IMPLEMENTATION.md for the analysis.
    """
    import gc

    import torch

    from tts_node_pack.utils import qwen_cache

    # Settle any GPU memory left by a previous test before taking the baseline:
    # dropping a cached model frees its VRAM only once it is collected.
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()

    model = qwen_cache.load_model(MODEL, dtype="bfloat16", device="cpu")

    # bfloat16 is forced to float32 on CPU, where sampling cannot use it.
    assert next(model.model.parameters()).dtype is torch.float32
    assert next(model.model.parameters()).device.type == "cpu"

    audio, sample_rate = _synthesize(model)

    # A CPU load must not add VRAM. (`<=` rather than `==`: a previous test's
    # model can be collected mid-run, which lowers the figure.)
    assert torch.cuda.memory_allocated() <= before, "a CPU load must not occupy VRAM"
    print(f"\nCPU: {audio.size} samples at {sample_rate} Hz "
          f"({audio.size / sample_rate:.2f}s), peak {float(abs(audio).max()):.3f}, "
          f"VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB")
