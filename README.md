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
| `dtype` | `bfloat16` (default), `float16` or `float32`. |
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
dependencies. After installing the pack, run the following inside an activated
InvokeAI environment, from the root of this node pack:

```bash
pip install -r requirements.txt
```

The Qwen3-TTS weights are downloaded on first use (or point `model_path` at a
local directory you have already downloaded).

## Compatibility

InvokeAI 7.x pins `transformers>=5.10.4,<5.11`, while upstream `qwen-tts` pins
`transformers==4.57.3`. That pin is a packaging constraint, not a runtime one:
Qwen's vendored modeling code targets Transformers' *internal* authoring API, and
several of those internals moved during the 5.x series.

This pack resolves the conflict by **vendoring** the Qwen3-TTS package and
applying a small introspection-based compatibility shim
(`vendor/qwen_tts/core/_compat.py`) instead of pinning Transformers. See
`vendor/qwen_tts/VENDORING.md` for provenance and re-sync notes.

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
