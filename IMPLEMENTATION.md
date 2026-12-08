# Implementation Plan — TTS Node - Community Node for InvokeAI

This document is the written plan for the node pack. It is kept in sync with the
work as it lands.

## Goals

1. A community node pack that loads **Qwen3-TTS-12Hz-1.7B-CustomVoice** and
   synthesizes speech from `text` + `speaker` + `instruct` (+ all generation
   parameters supported by the model).
2. A second node that turns the synthesized waveform into the object
   `encode_audio_latents` consumes — an **`LTX2AudioConditioningField`** — so the
   audio can drive an LTX-2 generation.
3. Resolve the **Transformers 4 vs 5** conflict via **Option B**: vendor the
   upstream Qwen `qwen_tts` package and apply our own introspection-based
   `_compat.py` shim, so it runs on InvokeAI 7.x's
   `transformers>=5.10.4,<5.11`.

## Current behavior

- The repository starts empty apart from `LICENSE` (MIT), `.gitignore` and
  `.liveai/`.
- No nodes, no vendored code, no tests.
- InvokeAI 7.x has **no audio primitive field** (`AudioField` / `AudioOutput` do
  not exist); audio exists only as packed latents, video tracks, or managed
  files.
- `LTX2AudioConditioningField` and `TensorField` are **not** exported by
  `invokeai.invocation_api`; they must be imported from
  `invokeai.app.invocations.fields`.
- Upstream `qwen-tts` 0.1.1 pins `transformers==4.57.3`, which is incompatible
  with InvokeAI 7.x (`transformers>=5.10.4,<5.11`).

## Expected behavior

- **Node A** (`Qwen3 TTS - Custom Voice`): loads the model (direct
  `from_pretrained`, module-level cache), synthesizes **24 kHz mono** audio, and
  outputs a **waveform** (`(1, samples)` float32) plus its `sample_rate`.
- **Node B** (`Encode Audio Latents - LTX-2`): takes the waveform, the LTX-2
  `audio_vae` and `vocoder`, and `fps` (default 24); calls
  `encode_audio_latents(...)` to produce packed, normalized `(1, L, 128)`
  latents; computes `num_frames` (snapped down to the 8n + 1 grid) and
  `num_audio_latents`; trims; and outputs an `LTX2AudioConditioningField` plus
  `num_frames` and `fps`.
- The vendored Qwen package imports and runs under InvokeAI's Transformers 5.x.

## Decisions

| # | Decision |
| --- | --- |
| 1 | Output contract **(a)**: TTS node emits a waveform; a separate node encodes it. |
| 2 | Model loading: **direct `from_pretrained`** with a module-level cache. |
| 3 | `source_video_name` sentinel: **`"tts"`**. |
| 4 | Speakers / languages exposed as **dropdowns**. |
| 5 | Expose **all** generation parameters. |
| 6 | `fps` default **24**; Node B also emits `num_frames` and `fps`. |
| 7 | Precision/attention: **bfloat16 + flash_attention_2**, fallback **sdpa**. |
| 8 | Written plan: **yes**; one commit per task, one task at a time, confirm before the next. |
| 9 | Vendoring: **B2** — upstream `main` + our own `_compat.py` shim. |
| 10 | Shim tolerates `transformers>=5.6,<6`. |
| 11 | Vendored snapshot re-synced manually when Qwen fixes upstream. |
| 12 | Node accepts a HF repo id **or** a local dir; runtime download allowed. |
| 13 | `gradio` dropped. |
| 14 | Waveform handoff: a small custom `AudioField { tensor_name: str, sample_rate: int }` in the pack. |

## Repository layout

```
__init__.py                     # mandatory: imports both node classes
requirements.txt                # transformers>=5.6,<6; accelerate>=1.12.0; librosa; torchaudio; soundfile; sox; onnxruntime; einops
README.md
LICENSE                         # MIT
NOTICE                          # Apache-2.0 attribution for vendored Qwen code
IMPLEMENTATION.md               # this file
nodes/
  __init__.py
  audio_field.py                # custom AudioField
  qwen3_tts_custom_voice.py     # Node A
  ltx2_encode_audio.py          # Node B
vendor/
  __init__.py
  qwen_tts/                     # vendored upstream main (relative imports preserved)
    core/_compat.py             # Transformers-5 shim
    ...
utils/
  __init__.py
  qwen_cache.py                 # module-level model cache + dtype/attn resolution
tests/
  __init__.py
  test_scaffold.py
  test_vendor_imports.py
  test_qwen_cache.py
  test_qwen3_tts_node.py
  test_ltx2_encode_audio.py
```

## Tasks (one commit each)

### Task 1 — Scaffold the node pack
Create `requirements.txt`, `README.md` (skeleton), `NOTICE`, the package
directories (`nodes/`, `vendor/`, `utils/`, `tests/` with `__init__.py`) and the
root `__init__.py`; update `.gitignore`.
- **Verify:** `tests/test_scaffold.py` asserts the files and package dirs exist.
- **Commit:** `chore: scaffold node pack repository (layout, requirements, NOTICE)`

### Task 2 — Vendor Qwen package + Transformers-5 shim
Copy upstream `main` `qwen_tts` into `vendor/qwen_tts/`; add
`vendor/qwen_tts/core/_compat.py` (introspection-based: `check_model_inputs` ->
`merge_with_config_defaults`, recreate the `"default"` RoPE initializer,
`create_causal_mask` `input_embeds`/`cache_position` detection, `MimiModel`
read-only attributes, explicit `pad_token_id`, `rope_scaling["type"] == "default"`
-> `None`); patch the vendored files to import from `_compat`. Preserve the
Apache-2.0 headers.
- **Verify:** `tests/test_vendor_imports.py` — `from vendor.qwen_tts import Qwen3TTSModel` succeeds under the installed Transformers; the shim helpers resolve.
- **Commit:** `feat(vendor): vendor Qwen3-TTS package with transformers-5 compatibility shim`

### Task 3 — Model cache utility
`utils/qwen_cache.py`: module-level cache keyed by `(path, dtype, attn)`;
resolves `flash_attention_2` -> `sdpa` fallback when flash-attn is absent.
- **Verify:** `tests/test_qwen_cache.py` with a stubbed loader (cache hit returns the same instance; fallback logic).
- **Commit:** `feat(utils): add Qwen3-TTS model cache with dtype/attention resolution`

### Task 4 — Node A: `Qwen3 TTS - Custom Voice`
Inputs: `text` (Textarea), `speaker` (dropdown, 9), `language` (dropdown, 10 +
Auto), `instruct` (Textarea, optional), `temperature`, `top_p`, `top_k`,
`repetition_penalty`, `max_new_tokens`, `do_sample`, `non_streaming_mode`,
`model_path`, dtype/attn. Calls the cache -> `generate_custom_voice`. Outputs
`AudioField` (waveform) + `sample_rate`.
- **Verify:** `tests/test_qwen3_tts_node.py` with a stubbed `Qwen3TTSModel` (shape/dtype, parameter passthrough, cache use).
- **Commit:** `feat(nodes): add Qwen3 TTS Custom Voice node`

### Task 5 — Node B: `Encode Audio Latents - LTX-2`
Inputs: `AudioField`, `audio_vae` (`VAEField`), `vocoder` (`LTX2VocoderField`),
`fps` (default 24). Calls `encode_audio_latents`; computes `num_frames` /
`num_audio_latents`; trims; guards against `< 9` frames. Outputs
`LTX2AudioConditioningField` (`source_video_name="tts"`) + `num_frames` + `fps`.
- **Verify:** `tests/test_ltx2_encode_audio.py` with stubbed VAE/vocoder (shape `(1, L, 128)`, 8n + 1 snapping, latent count, error path).
- **Commit:** `feat(nodes): add LTX-2 audio-latent encode node`

### Task 6 — Wire-up, docs, polish
Root `__init__.py` imports both nodes; README usage + manual-install
instructions + license note; optional example workflow JSON.
- **Verify:** import/schema test that both invocations register.
- **Commit:** `docs: wire up node pack, document usage and installation`

## Verification strategy

- Unit tests run with **pytest inside the InvokeAI environment**, so
  `invokeai.*` imports resolve.
- Node tests use **stubs** for the Qwen model and the LTX-2 VAE/vocoder
  (mirroring `tests/backend/ltx2/test_ltx2_audio_conditioning.py`), so no GPU or
  model weights are required.
- An optional, gated integration smoke test can load the real model.
