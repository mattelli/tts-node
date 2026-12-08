# TTS Node - Community Node for InvokeAI

A community node pack for [InvokeAI](https://github.com/invoke-ai/InvokeAI) that
synthesizes speech with **Qwen3-TTS** and turns it into **LTX-2 audio
conditioning latents**, so a generated voice can drive a video generation.

Synthesis is done by **`audiocpp_cli`** from
[audio.cpp](https://github.com/0xShug0/audio.cpp), a standalone C++ binary that
runs quantised GGUF models. The pack therefore installs **no Python dependency**
into InvokeAI's environment: the binary and the model weights are downloaded by
the pack itself, and the resulting WAV is read back with the standard library.

## Nodes

### `Qwen3 TTS` (category: audio)

Synthesizes speech with one of the Qwen3-TTS checkpoints. The `model` dropdown
picks the checkpoint, and the **variant** in its name decides which of the voice
inputs apply:

- **CustomVoice** (`*_customvoice_*`) — a packaged voice. Set `speaker`, and
  optionally `instruct` for a style.
- **Base** (`*_base_*`) — voice cloning. Set `voice_ref` to a reference WAV, plus
  `reference_text` with its transcript (or enable `x_vector_only_mode` to clone
  without one).
- **VoiceDesign** (`*_voicedesign_*`) — describe the voice in `instruct`, e.g.
  `A warm adult narrator`.

| Input | Description |
| --- | --- |
| `text` | The text to speak. |
| `model` | The Qwen3-TTS checkpoint (dropdown). Default `qwen3_tts_0_6b_customvoice_q8_0`: the same nine voices as the 1.7B, roughly three times faster. |
| `backend` | `cpu` (default) or `gpu`. `cpu` uses no VRAM, so the TTS model does not compete with the generation models; it is slower. `gpu` runs through Vulkan. |
| `speaker` | One of the nine packaged voices (dropdown). Used by CustomVoice models only. |
| `language` | The text's language, or `Auto` (dropdown). |
| `instruct` | A natural-language instruction: a style for CustomVoice (`speak angrily`), the voice description for VoiceDesign (`A warm adult narrator`). Ignored by Base models. |
| `voice_ref` | Path to a reference WAV to clone, for Base models. About 3 seconds of clean speech works best. |
| `reference_text` | Transcript of `voice_ref`. Improves cloning quality; leave empty and enable `x_vector_only_mode` to clone without one. |
| `x_vector_only_mode` | Clone from `voice_ref` using only its speaker embedding, so no transcript is needed. Base models only. |
| `do_sample`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_tokens`, `seed` | The generation parameters. `seed` 0 means a fresh random seed each run. |

**Outputs:** `audio` (a 24 kHz mono waveform) and `sample_rate`.

### `Encode Audio Latents - LTX-2` (category: conditioning)

Encodes a waveform into the object `encode_audio_latents` consumes, so it can
condition an LTX-2 generation. This is the mirror of InvokeAI's built-in
`Audio Conditioning - LTX-2`, which reads a soundtrack out of a clip; this takes
a waveform directly.

| Input | Description |
| --- | --- |
| `audio` | The waveform to condition on. |
| `audio_vae` | The LTX-2 audio VAE (connection). |
| `vocoder` | The LTX-2 vocoder, whose checkpoint carries the log-mel filters (connection). |
| `fps` | Frame rate used to convert the waveform's duration into a frame count. Default 24. |

**Outputs:** `audio_conditioning` (an `LTX2AudioConditioningField`), `num_frames`
and `fps`.

The waveform's own length decides the generation's: audio is encoded at 25
latents per second and the frame count is snapped **down** to the VAE's `8n + 1`
grid, so a generation is never asked to cover more picture than there is sound
for.

## Example workflow

`workflows/tts_to_video_ltx2.json` — *Text to Video with Speech - Qwen3 TTS + LTX-2*.
It synthesizes speech, encodes it, and generates a picture for it with LTX-2.5.
It is auto-imported into the workflow library when the pack is installed.

> This workflow has **not** been validated against a live InvokeAI instance; it is
> a starting point. Its LTX-2 model fields ship blank because each install assigns
> its own internal model IDs — pick them in the form after loading.

## Installation

**There is nothing to install.** The pack has no Python dependencies: it shells
out to a C++ binary and reads the WAV back with the standard library. InvokeAI's
Custom Node Manager clones the repository and that is enough.

The pack deliberately ships **no `requirements.txt`**: InvokeAI shows a
"Dependencies required" warning whenever a pack has one, and there is nothing to
install. (pytest, needed only to run the test suite, is documented under
[Development](#development).)

### What the pack downloads, and where

Both downloads land in the pack's own directory, which is git-ignored:

| What | Where | When |
| --- | --- | --- |
| The `audiocpp_cli` bundle (~170 MB) | `bin/` | When the pack is imported |
| The selected model's GGUF (1.7 GB for the 0.6B Q8_0) | `bin/models/` | On the first synthesis with that model |

The binary download is attempted at import so the first synthesis does not have
to wait for it. It is **non-fatal**: if it fails (no network, no space), the pack
still loads, a warning is logged, and the error is raised when the node actually
runs. The model location is fixed; the node does not let you change it.

The binary is chosen from the hardware present: an NVIDIA GPU or a Vulkan driver
gets the Vulkan build, otherwise the CPU build. **Linux only** — Windows and
macOS are not supported yet.

## Development

The test suite needs **pytest**, which InvokeAI ships only as a test extra
(`pytest>6.0.0; extra == "test"`), so a normal install does not include it.
Install it into InvokeAI's environment, then run the suite from the repository
root:

```bash
VIRTUAL_ENV=/path/to/Invoke/.venv uv pip install pytest
pytest
```

Tests that need `invokeai` (the node tests) skip themselves outside the InvokeAI
environment; run them there. The `audiocpp` tests are fully mocked — no network,
no binary, no model.

## Compatibility

The pack does not touch InvokeAI's Python environment, so it has no version
conflict with InvokeAI's own pins (`transformers`, `numpy`, …). Earlier versions
of this pack vendored a Qwen3-TTS package to work around a Transformers 5.x
conflict; that tree and its dependencies are gone.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the third-party components.
