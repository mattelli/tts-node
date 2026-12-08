# TTS Node - Community Node for InvokeAI

A community node pack for [InvokeAI](https://github.com/invoke-ai/InvokeAI) that
synthesizes speech with **Qwen3-TTS-12Hz-1.7B-CustomVoice** and turns it into
**LTX-2 audio conditioning latents**, so a generated voice can drive a video
generation.

## Nodes

### `Qwen3 TTS - Custom Voice` (category: audio)

Synthesizes speech from text, one of the model's nine premium voices, and an
optional natural-language style instruction.

| Input | Description |
| --- | --- |
| `text` | The text to speak. |
| `speaker` | One of the model's nine voices (dropdown). |
| `language` | The text's language, or `Auto` (dropdown). |
| `instruct` | Optional style instruction, e.g. `speak angrily`. Empty for the voice's default delivery. |
| `model_path` | A Hugging Face repo id or a local directory. Defaults to `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`. |
| `model_dir` | Where to download the model when `model_path` is a repo id. Empty (default) = InvokeAI's models folder, `<models_path>/qwen3-tts`. Ignored when `model_path` is a local directory. |
| `dtype` | `bfloat16` (default), `float16` or `float32`. Forced to `float32` on CPU, where bfloat16 sampling is unsupported. |
| `device` | Where to run the model: `cpu` (default) or `cuda:0`…`cuda:3`. `cpu` uses no VRAM, so the TTS model does not compete with the generation models; it is slower. |
| `attn_implementation` | `flash_attention_2` (default), `sdpa` or `eager`. Falls back to `sdpa` when flash-attn is not installed. |
| `do_sample`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_new_tokens`, `non_streaming_mode`, `seed` | The model's generation parameters. |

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

The Custom Node Manager clones this repository but does **not** install its Python
dependencies. Install them into the InvokeAI environment, from the root of this
node pack.

InvokeAI's launcher uses a **uv-managed virtual environment**, which has no `pip`
binary. Target it explicitly:

```bash
VIRTUAL_ENV=/path/to/Invoke/.venv uv pip install -r requirements.txt
```

(On a standard install that is usually `~/Invoke/.venv`.) If `uv` is not on your
`PATH`, install it first:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # or: pipx install uv
```

A concrete example, for a pack installed at `~/Invoke/nodes/tts-node`:

```bash
cd ~/Invoke/nodes/tts-node
VIRTUAL_ENV=~/Invoke/.venv uv pip install -r requirements.txt
```

If your InvokeAI instead runs in a pip-based environment, activate it and use:

```bash
python -m pip install -r requirements.txt
```

> **Do not** run a bare `pip install` outside the InvokeAI environment. On
> Debian/Ubuntu that hits the system Python and fails with
> `error: externally-managed-environment`, and installing into the wrong
> environment can break InvokeAI.

> A uv-managed venv has no `pip`, so `python -m pip` fails there with
> `No module named pip`. Use the `uv pip` form above for such an environment, or
> bootstrap pip once with `python -m ensurepip`.

`requirements.txt` pins `librosa<1` deliberately: librosa 1.x requires
numpy>=2.1, while InvokeAI pins `numpy<2.0.0`, so a bare `librosa` would drag
numpy to 2.x and break InvokeAI.

The Qwen3-TTS weights are downloaded on first use. By default they go into
InvokeAI's models directory, `<models_path>/qwen3-tts/<model-name>/` (usually
`~/Invoke/models/qwen3-tts/`), so they are visible to InvokeAI's disk management.
Set the node's **Model Directory** input to choose a different location, or point
**Model Path** at a local directory you have already downloaded (a local path is
used as-is and ignores Model Directory).

### Optional: voice cloning (25 Hz tokenizer)

The `Base` and `VoiceDesign` models use the 25 Hz tokenizer, which needs
`torchaudio`, `sox`, `onnxruntime` and `einops`. The `CustomVoice` node does not,
so those are commented out in `requirements.txt`; uncomment them to enable voice
cloning.

## Compatibility

InvokeAI 7.x pins `transformers>=5.10.4,<5.11`, while upstream `qwen-tts` pins
`transformers==4.57.3`. That pin is a packaging constraint, not a runtime one:
Qwen's vendored modeling code targets Transformers' *internal* authoring API, and
several of those internals moved during the 5.x series.

This pack resolves the conflict by **vendoring** the Qwen3-TTS package from
[`qwen-tts-compat`](https://github.com/cezarc1/qwen-tts-compat), an unofficial
fork that adds Transformers 5.x support, instead of pinning Transformers. See
`vendor/qwen_tts/VENDORING.md` for provenance and re-sync notes.

Depending on the fork directly was tried and rejected: its metadata declares
`torchaudio`, `sox`, `onnxruntime` and `einops` as hard dependencies (so a plain
install pulls a torch-mismatched `torchaudio` into InvokeAI's environment), and
installing it with `--no-deps` fails because the fork imports the 25 Hz tokenizer
eagerly. Vendoring lets us keep the fork's fixes *and* a lazy import of the 25 Hz
path, so the CustomVoice node needs neither.

## Development

```bash
pip install -r requirements.txt   # inside the InvokeAI environment
pytest                            # from the repository root
```

Tests that need `invokeai` (the node tests) skip themselves outside the InvokeAI
environment; run them there.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the vendored Apache-2.0
components.
