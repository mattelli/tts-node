# Implementation Plan — TTS Node - Community Node for InvokeAI

This document is the written plan for the node pack, kept in sync with the work
as it landed.

> **Status: Tasks 1–6 complete; Tasks 7–8 open.** Tasks 1–6 are implemented and
> committed. A real generation run then exposed a **runtime bug** in the vendored
> code (see "Open issue" below), which Tasks 7 and 8 address along with the model
> storage location. The verification line under each task is what was actually
> run. See the "Outcome" section at the end for the final state, the bugs found
> during implementation, and the known limitations.

## Open issue (found by a real generation run)

The pack installs, loads, registers both nodes, and the model downloads and
constructs — but **generation fails at runtime**:

```
Error while invoking ... (qwen3_tts_custom_voice):
Expected key.size(1) == value.size(1) to be true, but got false.
```

It fails inside the talker's attention during `generate`:

```
generate_custom_voice -> model.generate -> talker.generate -> transformers _sample
  -> talker forward -> decoder_layer -> self_attn -> sdpa_attention_forward
```

The talker is GQA (`num_attention_heads=16`, `num_key_value_heads=8`), so key and
value reach SDPA with mismatched head counts. My `_compat.py` shim covered the
*import-level* Transformers-5 moves (mask builders, RoPE registry,
`pad_token_id`) but **not the runtime shape/positioning fixes** that the
`qwen-tts-compat` fork already carries. Comparing the two trees shows the fork
also patches:

- `_ensure_inv_freq()` on both RoPE classes — `inv_freq` is a non-persistent
  buffer, so under `from_pretrained(device_map=...)` it is initialised on the
  `meta` device and materialises as **zeros**, destroying positional information.
- Causal-mask shape correction in `eager_attention_forward`.
- `position_ids` / cache-offset handling in the talker forward.

**Conclusion: Option B (hand-rolled shim) was the wrong call, or at least badly
executed.** Task 7 replaces it by depending on `qwen-tts-compat`, whose patches
are already proven to work; re-vendoring from the fork is kept as Plan B.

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
| 9 | Vendoring: **B2** — upstream `main` + our own `_compat.py` shim. **Superseded by Task 7** (see below). |
| 10 | Shim tolerates `transformers>=5.6,<6`. |
| 11 | Vendored snapshot re-synced manually when Qwen fixes upstream. **Superseded by Task 7.** |
| 12 | Node accepts a HF repo id **or** a local dir; runtime download allowed. |
| 13 | `gradio` dropped. |
| 14 | Waveform handoff: a small custom `AudioField { tensor_name: str, sample_rate: int }` in the pack. |
| 15 | **(Task 7)** Depend on `qwen-tts-compat` (the fork carrying the Transformers-5 runtime fixes), installed with `--no-deps`. Re-vendoring from the fork is **Plan B**. |
| 16 | **(Task 8)** Store the model under InvokeAI's models directory (`<models_path>/qwen3-tts/`), not the user's HF home cache. Download is automatic on first run; the node exposes a `model_dir` input (default = InvokeAI's models folder); the existing HF-cache copy is left alone. |

## Repository layout

The layout below is the **target** state (after Tasks 7 and 8). The `vendor/`
tree is removed by Task 7.

```
__init__.py                     # mandatory: imports both node classes
requirements.txt                # qwen-tts-compat (--no-deps); transformers>=5.6,<6; accelerate>=1.12.0; librosa<1; soundfile
README.md
LICENSE                         # MIT
NOTICE                          # third-party attributions
IMPLEMENTATION.md               # this file
nodes/
  __init__.py
  audio_field.py                # custom AudioField
  qwen3_tts_custom_voice.py     # Node A (gains a model_dir input in Task 8)
  ltx2_encode_audio.py          # Node B
utils/
  __init__.py
  qwen_cache.py                 # module-level model cache + dtype/attn resolution
tests/
  __init__.py
  test_scaffold.py
  test_vendor_imports.py        # retargeted at the installed qwen_tts (Task 7)
  test_qwen_cache.py
  test_qwen3_tts_node.py
  test_ltx2_encode_audio.py
```

**Current state (Tasks 1–6):** as above, plus `vendor/__init__.py` and
`vendor/qwen_tts/` (the vendored upstream tree with our `core/_compat.py` shim),
which Task 7 removes.

## Tasks (one commit each)

### Task 1 — Scaffold the node pack ✅
Create `requirements.txt`, `README.md` (skeleton), `NOTICE`, the package
directories (`nodes/`, `vendor/`, `utils/`, `tests/` with `__init__.py`) and the
root `__init__.py`; update `.gitignore`.
- **Verify:** `tests/test_scaffold.py` asserts the files and package dirs exist.
- **Commit:** `chore: scaffold node pack repository (layout, requirements, NOTICE)`

### Task 2 — Vendor Qwen package + Transformers-5 shim ✅
Copy upstream `main` `qwen_tts` into `vendor/qwen_tts/`; add
`vendor/qwen_tts/core/_compat.py` (introspection-based: `check_model_inputs` ->
`merge_with_config_defaults`, recreate the `"default"` RoPE initializer,
`create_causal_mask` `input_embeds`/`cache_position` detection, `MimiModel`
read-only attributes, explicit `pad_token_id`, `rope_scaling["type"] == "default"`
-> `None`); patch the vendored files to import from `_compat`. Preserve the
Apache-2.0 headers.
- **Verify:** `tests/test_vendor_imports.py` — `from vendor.qwen_tts import Qwen3TTSModel` succeeds under the installed Transformers; the shim helpers resolve.
- **Commit:** `feat(vendor): vendor Qwen3-TTS package with transformers-5 compatibility shim`

### Task 3 — Model cache utility ✅
`utils/qwen_cache.py`: module-level cache keyed by `(path, dtype, attn)`;
resolves `flash_attention_2` -> `sdpa` fallback when flash-attn is absent.
- **Verify:** `tests/test_qwen_cache.py` with a stubbed loader (cache hit returns the same instance; fallback logic).
- **Commit:** `feat(utils): add Qwen3-TTS model cache with dtype/attention resolution`

### Task 4 — Node A: `Qwen3 TTS - Custom Voice` ✅
Inputs: `text` (Textarea), `speaker` (dropdown, 9), `language` (dropdown, 10 +
Auto), `instruct` (Textarea, optional), `temperature`, `top_p`, `top_k`,
`repetition_penalty`, `max_new_tokens`, `do_sample`, `non_streaming_mode`,
`model_path`, dtype/attn. Calls the cache -> `generate_custom_voice`. Outputs
`AudioField` (waveform) + `sample_rate`.
- **Verify:** `tests/test_qwen3_tts_node.py` with a stubbed `Qwen3TTSModel` (shape/dtype, parameter passthrough, cache use).
- **Commit:** `feat(nodes): add Qwen3 TTS Custom Voice node`

### Task 5 — Node B: `Encode Audio Latents - LTX-2` ✅
Inputs: `AudioField`, `audio_vae` (`VAEField`), `vocoder` (`LTX2VocoderField`),
`fps` (default 24). Calls `encode_audio_latents`; computes `num_frames` /
`num_audio_latents`; trims; guards against `< 9` frames. Outputs
`LTX2AudioConditioningField` (`source_video_name="tts"`) + `num_frames` + `fps`.
- **Verify:** `tests/test_ltx2_encode_audio.py` with stubbed VAE/vocoder (shape `(1, L, 128)`, 8n + 1 snapping, latent count, error path).
- **Commit:** `feat(nodes): add LTX-2 audio-latent encode node`

### Task 6 — Wire-up, docs, polish ✅
Root `__init__.py` imports both nodes; README usage + manual-install
instructions + license note; optional example workflow JSON.
- **Verify:** import/schema test that both invocations register.
- **Commit:** `docs: wire up node pack, document usage and installation`

### Task 7 — Depend on `qwen-tts-compat` — OPEN

Replace the hand-rolled `_compat.py` shim with the fork that already carries the
Transformers-5 runtime fixes, so generation actually runs.

**Why:** a real generation run fails in the talker's attention
(`Expected key.size(1) == value.size(1)`). The fork patches the runtime behaviour
my shim missed — zeroed `inv_freq` under `device_map`, causal-mask shape
correction, and `position_ids`/cache-offset handling (see "Open issue").

**Fork:** https://github.com/cezarc1/qwen-tts-compat (PyPI `qwen-tts-compat`,
Apache-2.0, import package stays `qwen_tts`).

**Decision: option (b) — depend on `qwen-tts-compat`.** Delete `vendor/qwen_tts/`
and add the fork to `requirements.txt`. Re-vendoring from the fork's patched tree
is kept as **Plan B** if the dependency proves problematic.

**⚠️ Dependency caveat (verified by dry run).** The fork's metadata declares
`librosa`, `torchaudio`, `sox`, `onnxruntime` and `einops` as **hard**
dependencies, so a plain `uv pip install qwen-tts-compat` pulls
`torchaudio==2.11.1` and `sox==1.5.0` into InvokeAI's environment. `torchaudio` is
version-locked to torch (InvokeAI runs torch 2.13, torchaudio's latest is 2.11.1),
so that is a mismatch we do not want. The fork's *code* does not need them for
the 12 Hz path — it already imports the 25 Hz tokenizer lazily and its 12 Hz
modeling imports none of them. So install it **without its dependency metadata**:

```bash
VIRTUAL_ENV=/path/to/Invoke/.venv uv pip install --no-deps qwen-tts-compat
```

`requirements.txt` then lists the fork plus the dependencies we actually need
(`librosa<1`, `soundfile`), with a comment explaining the `--no-deps` install and
why. Verified: `uv pip install --dry-run --no-deps qwen-tts-compat` installs only
the fork itself.

**Work:**
- Delete `vendor/qwen_tts/` (and `vendor/` if it becomes empty) and
  `vendor/qwen_tts/VENDORING.md`.
- Add `qwen-tts-compat` to `requirements.txt`, with the `--no-deps` note.
- Update `utils/qwen_cache.py`'s lazy import from `..vendor.qwen_tts` to the
  installed `qwen_tts`.
- Update `NOTICE` (drop the vendored-code attribution; note the dependency).
- Update `README.md`: the install command, and the compatibility section.
- Update `tests/test_vendor_imports.py`: it currently imports `vendor.qwen_tts`
  and loads `_compat.py` by path. Retarget it at the installed `qwen_tts`, and
  drop the tests that only exercised our own shim.
- Keep the `MimiModel` read-only-attribute fix only if the fork still needs it
  (check; the fork's tree is the reference).

- **Verify:** (1) the test suite passes in the InvokeAI environment; (2) **a real
  generation** — load the 1.7B model and call `generate_custom_voice`, asserting
  non-empty 24 kHz audio. This is the check that was missing before.
- **Commit:** `fix(deps): depend on qwen-tts-compat for transformers-5 support`

### Task 8 — Store the model under InvokeAI's models directory — OPEN

The model currently downloads to the user's Hugging Face home cache
(`~/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice`), which
is invisible to InvokeAI's model manager and outside its disk management. Move it
under InvokeAI's models directory.

**Target:** `<models_path>/qwen3-tts/<model-name>/`, where `models_path` comes
from InvokeAI's config (`context.config.get().models_path`, e.g.
`/home/max/Invoke/models`).

**Decisions (settled):**
- **Download is automatic on first run** — no separate manual step. The node
  downloads the model the first time it is invoked.
- **The node exposes a `model_dir` input** so the user can choose the location.
  The **default is InvokeAI's models folder** (`<models_path>/qwen3-tts/`).
- **The existing HF-cache copy is left alone** — do not delete it, and do not
  document reclaiming the space.

**Approach:**
- Add a `model_dir` input (default empty = resolve at run time). When empty,
  resolve `<models_path>/qwen3-tts/` from `context.config.get().models_path`,
  falling back to the HF cache when the config is unavailable.
- Download with `huggingface_hub.snapshot_download(..., local_dir=<dest>)` so the
  snapshot lands in a plain directory rather than the content-addressed `blobs/`
  cache, then load from that directory.
- Keep `model_path` accepting a HF repo id **or** a local directory
  (decision 12): an explicit local path still wins; only the default repo id is
  redirected through `model_dir`.
- Document the location and the `model_dir` input in the README.

- **Verify:** a test asserting the resolved destination is under `models_path`
  (and that an explicit `model_dir` overrides it), plus — in the InvokeAI
  environment — a real download landing in that directory.
- **Commit:** `feat(nodes): store the Qwen3-TTS model under InvokeAI's models directory`

## Verification strategy

- Unit tests run with **pytest inside the InvokeAI environment**, so
  `invokeai.*` imports resolve.
- Node tests use **stubs** for the Qwen model and the LTX-2 VAE/vocoder
  (mirroring `tests/backend/ltx2/test_ltx2_audio_conditioning.py`), so no GPU or
  model weights are required.
- An optional, gated integration smoke test can load the real model.

## Outcome

Tasks 1–6 are implemented, verified and committed — one commit per task. Tasks 7
and 8 are open (see above).

| Task | Commit |
| --- | --- |
| 1 — Scaffold | `chore: scaffold node pack repository (layout, requirements, NOTICE)` |
| 2 — Vendor + shim | `feat(vendor): vendor Qwen3-TTS package with transformers-5 compatibility shim` |
| 3 — Model cache | `feat(utils): add Qwen3-TTS model cache with dtype/attention resolution` |
| 4 — Node A | `feat(nodes): add Qwen3 TTS Custom Voice node` |
| 5 — Node B | `feat(nodes): add LTX-2 audio-latent encode node` |
| 6 — Wire-up | `docs: wire up node pack, document usage and installation` |

`python -m pytest` reports **33 passed** inside the InvokeAI environment, and
**18 passed, 15 skipped** outside it. The skips are the tests that need
`invokeai`.

**What those tests do *not* cover: a real generation.** They verify registration,
parameter passthrough, the encode node's output, model *construction*, and the
workflow's shape — but not loading the weights and synthesizing audio. That gap
is exactly where the runtime bug (see "Open issue") hid, and Task 7 closes it.

### Bugs found and fixed during implementation

1. `.gitignore`'s `models/` rule silently excluded the vendored `core/models/`
   package — narrowed to `/models/`.
2. `Bottleneck` was used but not imported in Node A.
3. `utils/qwen_cache.py` imported the vendored package absolutely
   (`from vendor.qwen_tts import ...`). InvokeAI loads a pack as a *top-level*
   package and does not put the pack directory on `sys.path`, so that import
   would have failed at load time — made relative.
4. The root `__init__.py` (required by InvokeAI) broke the whole test suite:
   pytest's default import mode walks up from `tests/`, finds the root package
   and imports the pack itself as a test module, which needs `invokeai`. Fixed
   with `--confcutdir=tests` in `pytest.ini`.

### Deviations from the plan

- The vendored copy is upstream `main` at `022e286b` (2026-03-17), not a moving
  target; `cli/` and `__main__.py` were dropped.
- `rope_scaling` is left intact rather than nulled when `rope_type == "default"`:
  the talker's `rope_scaling` carries `mrope_section`/`interleaved`, which the
  attention code reads. The shim resolves the missing `"default"` initializer
  instead.
- The example workflow does **not** wire `video_output.source_audio`: that input
  muxes a source *clip's* audio back in (it calls `context.videos.get_path` on
  `source_video_name`), and a synthesized waveform has no source clip. The
  `"tts"` sentinel still satisfies the required field on the conditioning object.

### Known limitations

- **Generation does not run yet** under Transformers 5.x — see "Open issue".
  Task 7 fixes it.
- The model is stored in the user's Hugging Face home cache, not InvokeAI's
  models directory, so it is invisible to the model manager. Task 8 moves it.
- The example workflow has **not** been validated against a live InvokeAI
  instance; its LTX-2 model fields ship blank because each install assigns its
  own internal model IDs.
- The vendored code is a snapshot; re-sync manually when the fork or upstream
  moves (Task 7 changes which tree is vendored).
- `qwen-tts`'s runtime dependencies (librosa, soundfile; and torchaudio, sox,
  einops, onnxruntime for the 25 Hz path) are listed in `requirements.txt` for
  manual install — the Custom Node Manager does not install them.
- Installing `requirements.txt` modifies the InvokeAI environment. `librosa` is
  pinned `<1` because librosa 1.x requires numpy>=2.1 while InvokeAI pins
  `numpy<2.0.0`; a bare `librosa` breaks InvokeAI. InvokeAI's launcher uses a
  uv-managed venv with no `pip`, so the install command is
  `VIRTUAL_ENV=/path/to/Invoke/.venv uv pip install -r requirements.txt`.
