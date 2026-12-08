# Implementation Plan — TTS Node - Community Node for InvokeAI

This document is the written plan for the node pack, kept in sync with the work
as it landed.

> **Status: Tasks 1–10 complete on `main`.** Tasks 1–9 built the pack on the
> transformers backend; Task 7 fixed the runtime bug a real generation run
> exposed, Task 8 moved the model storage into InvokeAI's models directory, and
> Task 9 added a `device` input (default `cpu`) so the model stops competing with
> the generation models for VRAM, which required fixing a second bug that broke
> CPU generation. **Task 10 replaced that whole backend with `audiocpp_cli` from
> [audio.cpp](https://github.com/0xShug0/audio.cpp)**, which removed the vendored
> Qwen tree, the `librosa`/`soundfile` dependencies and the two open bugs below
> along with them. Its decisions are recorded as 19–35 and the binary, backend
> mapping and a real synthesis were **verified on this machine** before
> implementation. Task 10 had **no written plan** (Decision 28): it was
> implemented task-by-task, asking before each commit. The verification line under
> each task is what was actually run. See the "Outcome" section at the end for the
> final state, the bugs found during implementation, and the known limitations.

## Closed by Task 10: CPU synthesis intermittently returned NaN

**Status: closed — the backend that had this bug no longer exists.** On the
transformers backend, CPU synthesis returned all-NaN audio in roughly **30% of
runs** when a GPU model had been loaded earlier in the same process. It
reproduced in plain Python (no pytest), so it was a real defect, not a test
artifact.

```
GPU: 103680 samples at 24000 Hz (4.32s), peak 0.715     <- fine
CPU: array([nan, nan, nan, ...])                        <- all NaN
```

What was established:

- CPU-only, repeated in one process: **stable** (6/6 clean).
- GPU-then-CPU in plain Python: **2/6 NaN** — a real ~30% failure rate.
- The RoPE `inv_freq` buffers were **uninitialised memory** under
  `device_map="cpu"`. They were non-finite on every load, with different garbage
  each time (`[3.4e-19, 0.0, 0.0]`, `[1.2e-16, 0.0, 0.0]`, …).
- The `_ensure_inv_freq` guard (fixed in Task 9) **did** fire and repair them —
  traced and confirmed.

**Leading hypothesis (never confirmed):** the guard tested only for an *all-zero*
or *non-finite* buffer. When the uninitialised garbage happened to be **finite**
but wrong, the guard did not fire and the RoPE frequencies were incorrect, which
propagated to NaN. That would have explained the intermittency exactly.

**Resolution:** Task 10 deleted the vendored tree and `utils/qwen_cache.py`, so
the bug and its leading hypothesis are moot. The CPU path now goes through
`audiocpp_cli`, which has no such buffer.

The CPU real-generation test was marked `xfail` to record this honestly rather
than leave a flaky test; Task 10 deleted that test along with the backend.

## Closed by Task 7: generation failed at runtime

**Status: closed.** On the transformers backend the pack installed, loaded,
registered both nodes, and the model downloaded and constructed — but
**generation failed at runtime**:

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
executed.** Task 7 replaced it by re-vendoring from `qwen-tts-compat`, whose
patches are proven to work. **Resolved:** a real generation now succeeds —
40.88 s of 24 kHz audio, peak amplitude 0.959 (see Task 7).

## Goals

> **Note:** these are the goals as originally written, before Task 10. Goals 1
> and 3 were superseded: the pack now supports the whole `qwen3_tts` family
> (CustomVoice, Base and VoiceDesign) through `audiocpp_cli`, and the
> Transformers conflict no longer exists because the pack no longer uses
> Transformers. See Task 10 and the Outcome.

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
| 15 | **(Task 7)** Re-vendor from `qwen-tts-compat` (the fork carrying the Transformers-5 runtime fixes), re-applying our lazy 25 Hz import. Depending on the fork was tried and rejected — it cannot be installed cleanly. |
| 16 | **(Task 8)** Store the model under InvokeAI's models directory (`<models_path>/qwen3-tts/`), not the user's HF home cache. Download is automatic on first run; the node exposes a `model_dir` input (default = InvokeAI's models folder); the existing HF-cache copy is left alone. |
| 17 | **(Task 9)** The node exposes a `device` input as a **dropdown of fixed choices** (`cpu`, `cuda:0`, `cuda:1`, …). The **default is `cpu`**, so the TTS model does not compete with the generation models for VRAM. |
| 18 | **(Task 10)** Replace the transformers backend with **`audiocpp_cli`** (audio.cpp), driven as a subprocess. **CLI, not server** — no daemon to run. Developed on a **branch** (`main`). |
| 19 | **(Task 10)** **One node per family**, not per model: the node handles the `qwen3_tts` family and a `model` dropdown selects one of its models, each with its own description. |
| 20 | **(Task 10)** The node is **renamed to `qwen3_tts`** (module `nodes/qwen3_tts.py`, class `Qwen3TTSInvocation`); the old `qwen3_tts_custom_voice` type id is removed and the codebase (entry point, workflow, tests) updated. |
| 21 | **(Task 10)** Drop `dtype` and `attn_implementation` and `non_streaming_mode`; expose a **`backend` dropdown of `cpu`/`gpu` only**; `language` uses a mapping table; `seed=0` remaps to the CLI's `--seed -1`; `max_new_tokens` is renamed `max_tokens`. (`model_dir` is later removed as an input — see Decision 34.) |
| 22 | **(Task 10)** The node covers **CustomVoice, Base and VoiceDesign**; the selected model's variant enables/disables the relevant inputs (speaker / voice reference / design instruction). |
| 23 | **(Task 10)** Backend mapping is **measured, not assumed**: `gpu` → `--backend vulkan --device 0` (discrete NVIDIA GPU, `Vulkan:0`), `cpu` → `--backend cpu`. No `--device` input. |
| 24 | **(Task 10)** WAV read-back uses **stdlib `wave` + `numpy`**, not `soundfile`: the CLI writes PCM16 and `soundfile` is not in InvokeAI's venv, so using it would re-add the Python dependency goal 1 removes. |
| 25 | **(Task 10)** The binary bundle is downloaded into **`bin/` at the repository root, git-ignored**. |
| 26 | **(Task 10)** The `model` dropdown offers **every TTS model of the implemented family** (`qwen3_tts`), i.e. all packages `tools/model_manager_v2.py list` reports for the family, across variants and precisions. |
| 27 | **(Task 10)** The CLI writes its WAV into a **`wav/` folder at the repository root**, and that folder is **emptied at the start of every synthesis** (the CLI needs a real file, not a pipe). |
| 28 | **(Task 10)** **No written plan for Task 10**: implement task-by-task and ask before each commit. |
| 29 | **(Task 10)** The `bin/` bundle is downloaded and unpacked **when the node pack is imported**, not lazily on first synthesis. |
| 30 | **(Task 10)** Provisioning is guarded by a **file lock** in `bin/`, so two concurrent imports cannot race. |
| 31 | **(Task 10)** Hardware detection order: **NVIDIA first, then Vulkan, else CPU** — pick the matching asset. |
| 32 | **(Task 10)** The binary download **tracks the latest release** (queries the GitHub releases API), not a pinned version. |
| 33 | **(Task 10)** A failed download **raises a clear error naming the URL and the target path** — no silent fallback. |
| 34 | **(Task 10)** `model_dir` is **no longer an input**; the model location is fixed and only **shown to the user**, not configurable. |
| 35 | **(Task 10)** Import-time provisioning is **non-fatal**: it attempts the download, logs a clear warning on failure, and only **raises when a node actually runs**. A slow or failed download must not block or break InvokeAI's startup. |
| 36 | **(Task 10)** **`requirements.txt` is deleted**, not emptied: InvokeAI shows a "Dependencies required" warning whenever a pack has one, and the pack has no runtime Python dependency. `pytest`, needed only for the test suite, is documented under Development instead. |

## Repository layout

The layout below is the **target** state (after Tasks 7 and 8). Task 7 replaces
the vendored tree's contents with the fork's patched tree, so `vendor/qwen_tts/`
stays but its provenance changes.

```
__init__.py                     # mandatory: imports both node classes
requirements.txt                # transformers>=5.6,<6; accelerate>=1.12.0; librosa<1; soundfile
README.md
LICENSE                         # MIT
NOTICE                          # third-party attributions
IMPLEMENTATION.md               # this file
nodes/
  __init__.py
  audio_field.py                # custom AudioField
  qwen3_tts_custom_voice.py     # Node A (gains a model_dir input in Task 8)
  ltx2_encode_audio.py          # Node B
vendor/
  __init__.py
  qwen_tts/                     # vendored from qwen-tts-compat (Task 7)
    core/_compat.py             # the fork's Transformers-5 shim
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

**Current state (Tasks 1–6):** as above, but `vendor/qwen_tts/` is the upstream
`main` snapshot with our own `core/_compat.py` shim. Task 7 replaces it with the
fork's tree.

**Target state after Task 10** (the transformers backend is gone):

```
__init__.py                     # mandatory: imports both node classes; provisions the binary
README.md
LICENSE                         # MIT
NOTICE                          # third-party attributions (audio.cpp, Apache-2.0)
IMPLEMENTATION.md               # this file
pytest.ini                      # --confcutdir=tests
nodes/
  __init__.py
  audio_field.py                # custom AudioField (unchanged)
  qwen3_tts.py                  # Node A, renamed from qwen3_tts_custom_voice.py
  ltx2_encode_audio.py          # Node B (unchanged)
utils/
  __init__.py
  audiocpp.py                   # provision the binary at import, build args, run, read WAV
bin/                            # git-ignored: the downloaded audiocpp_cli bundle + models
wav/                            # git-ignored: the CLI's WAV output, emptied each synthesis
workflows/
  tts_to_video_ltx2.json        # example workflow (tts node renamed)
tests/
  __init__.py
  conftest.py
  test_scaffold.py
  test_audiocpp.py              # binary resolution, argument building, WAV read-back
  test_qwen3_tts_node.py
  test_ltx2_encode_audio.py
  test_pack_registration.py
```

`vendor/qwen_tts/` and `utils/qwen_cache.py` are deleted by Task 10.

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

### Task 7 — Re-vendor from `qwen-tts-compat` ✅

Replace the hand-rolled `_compat.py` shim with the fork's tree, which already
carries the Transformers-5 runtime fixes, so generation actually runs.

**Why:** a real generation run fails in the talker's attention
(`Expected key.size(1) == value.size(1)`). The fork patches the runtime behaviour
my shim missed — zeroed `inv_freq` under `device_map`, causal-mask shape
correction, and `position_ids`/cache-offset handling (see "Open issue").

**Fork:** https://github.com/cezarc1/qwen-tts-compat (Apache-2.0, import package
`qwen_tts`). Pinned commit: `eeb92abbabcd6bf416fa2aa08646e2c85fa18c60`
(2026-07-25).

**Decision: option (a) — re-vendor from the fork's patched tree.** Option (b)
(depend on `qwen-tts-compat`) was tried first and **rejected**, because it cannot
be installed cleanly:

- **With dependencies:** the fork declares `librosa`, `torchaudio`, `sox`,
  `onnxruntime` and `einops` as **hard** dependencies, so it pulls
  `torchaudio==2.11.1` (built for torch 2.11; InvokeAI runs torch 2.13) and `sox`
  into InvokeAI's environment.
- **With `--no-deps`:** `import qwen_tts` **fails** with
  `ModuleNotFoundError: No module named 'sox'`, because the fork imports the
  25 Hz tokenizer **eagerly** (`inference/qwen3_tts_tokenizer.py` imports
  `tokenizer_25hz.modeling_qwen3_tts_tokenizer_v1`, whose `vq/speech_vq.py` does
  `import sox`, `import onnxruntime`, `import torchaudio.compliance.kaldi`).
  Verified by running the import with those packages absent.

The eager 25 Hz import is exactly what our Part-B fix removed, and the fork never
made that fix. Re-vendoring lets us keep the fork's runtime fixes *and* the lazy
import, with no third-party runtime dependency.

**Work:**
- Replace `vendor/qwen_tts/` with the fork's `qwen_tts/` at the pinned commit.
- Drop `cli/` and `__main__.py` (the Gradio demo is unused).
- **Re-apply the lazy 25 Hz import** (Part B), which the fork lacks:
  - `core/__init__.py`: PEP 562 `__getattr__` for the two V1 names; V2 names
    eager. (The fork already does this — verify and keep.)
  - `inference/qwen3_tts_tokenizer.py`: the fork imports the V1 names **eagerly**
    at module scope. Move them behind the `_register_tokenizers()` helper, which
    registers V2 always and V1 only when importable.
- Keep the `MimiModel` `upsample`/`decoder_transformer` handling: the fork still
  assigns them, which is fine on InvokeAI's transformers 5.10.4 (those names do
  not exist there) but breaks on 5.23+ where they are read-only properties. Keep
  our version that drops them.
- Update `vendor/qwen_tts/VENDORING.md` with the new provenance (fork + commit)
  and the list of changes we re-applied.
- Update `NOTICE` to credit the fork.
- `requirements.txt` is unchanged (`librosa<1`, `soundfile`); no new dependency.
- `utils/qwen_cache.py` keeps importing `..vendor.qwen_tts` (no change).

- **Verify:** (1) the test suite passes in the InvokeAI environment; (2) **a real
  generation** — load the 1.7B model and call `generate_custom_voice`, asserting
  non-empty 24 kHz audio. This is the check that was missing before.
- **Commit:** `fix(vendor): re-vendor from qwen-tts-compat for the transformers-5 runtime fixes`

### Task 8 — Store the model under InvokeAI's models directory ✅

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

### Task 9 — Add a `device` input so the model can run on CPU ✅

The node always loads the model onto the GPU. Measured: **4.62 GB** of VRAM for
the 1.7B model, on a 16 GB card that also holds the LTX-2 stack (VAE, Gemma-4
encoder and connectors ≈ 19 GB loaded, 10.2 GB in VRAM during a real run). The
TTS model competes with the generation models for VRAM, and that is what caused
an out-of-memory failure when a generation was attempted while InvokeAI was up.

**Decision: the node exposes a `device` input, a dropdown of fixed choices, with
`cpu` as the default.** CPU synthesis is slower but uses **0 GB VRAM**, which is
the right default for a short one-shot synthesis on a card that is already busy.

**Why this is not just wiring — a real bug blocks CPU.** Verified: the model
loads on CPU (9.1 s, 0 GB VRAM) but generation fails with
`probability tensor contains either inf, nan or element < 0`. The cause is that
the RoPE `inv_freq` buffers come out as **NaN** under `device_map="cpu"`:

```
model.rotary_emb:                [2.08e-13, 0.0, 0.0, 0.0, 7.0e-45, 0.0]  any nan: True
code_predictor.model.rotary_emb: [6.94e-14, 0.0, 0.0, 0.0, 7.0e-45, 0.0]  any nan: True
```

The fork's `_ensure_inv_freq()` guard is meant to catch exactly this, but it
tests `not bool(torch.any(buf != 0).item())` — "is the buffer all zeros?". The
buffer is **not** all zeros (it is denormal garbage with NaN mixed in), so the
guard does not fire and the NaN reaches the logits. Repairing the two buffers by
hand makes CPU generation succeed (120 960 samples at 24 kHz, peak 0.820), which
confirms the diagnosis.

**Work:**
- **Fix `_ensure_inv_freq`** in the vendored tree: also treat a non-finite buffer
  as needing recomputation (`not bool(torch.isfinite(buf).all())`), not only an
  all-zero one. Record it in `VENDORING.md`.
- **Add a `device` input** to Node A: a `Literal` dropdown of fixed choices
  (`cpu`, `cuda:0`, `cuda:1`, …), default `cpu`. `qwen_cache.load_model()`
  already takes a `device` argument, so this is mostly wiring; the cache key
  already includes the device, so a CPU- and a GPU-loaded model coexist.
- **Force `float32` when the device is CPU.** `torch.multinomial` does not
  support bfloat16 on CPU, so a CPU load with the default `bfloat16` would fail
  at sampling. Either force `float32` for CPU or reject `bfloat16`+CPU with a
  named error.
- **Document the trade-off** in the README: CPU uses no VRAM but is markedly
  slower (a 64-token CPU synthesis took ~2 min against ~30 s on GPU for the full
  test).

- **Verify:** (1) unit tests for the device resolution and the CPU dtype rule;
  (2) **a real CPU generation** — load on CPU and synthesize, asserting non-empty
  24 kHz audio and 0 GB VRAM allocated; (3) **a real GPU generation** still
  succeeds.
- **Commit:** `feat(nodes): add a device input so the TTS model can run on CPU`

### Task 10 — Replace the transformers backend with `audiocpp_cli` ✅

Rewrite the TTS node to shell out to **`audiocpp_cli`** from
[audio.cpp](https://github.com/0xShug0/audio.cpp) instead of loading the model in
Python through transformers.

**Why.** Four goals, all of which the current backend fails:

1. **Stop touching InvokeAI's Python environment.** Today `requirements.txt`
   installs `librosa<1` and `soundfile` into InvokeAI's venv, and the vendored
   Qwen package brings a transformers-5 shim and a fork's patches. `audiocpp_cli`
   is a standalone C++ binary with no Python dependency. `numpy` and
   `huggingface_hub` are already present in InvokeAI's venv, and `pytest` — needed
   only to run the test suite — is a test extra the developer installs once, so
   the pack needs no Python dependency at all. `requirements.txt` was therefore
   **deleted**: InvokeAI shows a "Dependencies required" warning whenever a pack
   has one, and there is nothing for a user to install.
2. **Use small GGUF models.** Q8_0 quants: 2.82 GB for the 1.7B CustomVoice,
   1.71 GB for the 0.6B.
3. **Faster generation.** ggml-optimised C++ with quantised weights, against
   PyTorch on unquantised bf16/fp32.
4. **Support several TTS models with one node per family.** audio.cpp has 100+
   audio models across families; a per-family node with a model dropdown lets
   each model be described in the node pack.

**Decision: use the CLI, not the server.** No daemon to run or supervise.

**⚠️ Known cost of the CLI (from audio.cpp's own docs):** *"a process per
request; weights reload every time"*. The server keeps models warm; the CLI does
not. This is accepted behavior, it also allow to automatically free the memory.

**Facts established during research:**

- **License: Apache-2.0** (ShugoAI LLC) — permissive.
- **Prebuilt binaries exist** — no build needed. Ubuntu x64 assets include
  `cpu`, `cpu-portable`, `cuda12.8-colab`, `vulkan`, `vulkan-portable`, `rocm`;
  plus matching `cudart`/`lib` archives. Latest release at the time of writing:
  **v0.9.8**.
- **The Linux CUDA prebuilt does not run on this machine.** This GPU is an RTX
  5070 Ti = **compute capability 12.0 (Blackwell)** (`nvidia-smi` → `compute_cap
  12.0`). The only Ubuntu CUDA asset in every release is
  `…-cuda12.8-colab`, and its CI builds it with
  `-DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;90` — **no `120`, no PTX** — so it
  fails with "no kernel image available". The `cuda13.3` build the earlier plan
  named exists **only for Windows** (Linux ships `cuda13.3` as `cudart`/`lib`
  archives, not a CLI). GPU options are therefore: **(a)** the **Vulkan
  portable** prebuilt (arch-independent, works on Blackwell through the NVIDIA
  Vulkan ICD, which is present), or **(b)** build CUDA from source with
  `-DCMAKE_CUDA_ARCHITECTURES=120a`, or **(c)** CPU only.
- **`audiocpp_model_manager` is not shipped in the Linux bundles.** The Linux
  `bin` bundles stage only `LICENSE`, `tools/` and `model_specs/`; the native
  manager is built for Windows and the colab server only. Model download on
  Linux therefore uses the bundled `tools/model_manager_v2.py` (pure Python 3,
  no third-party packages) or `huggingface_hub` directly.

**Verified on this machine (v0.9.8 `vulkan-portable`, real runs):**

- The bundle unpacks to `audiocpp_cli`, `audiocpp_gguf`, `audiocpp_server`,
  `libggml*.so` and `model_specs/` — **no `audiocpp_model_manager`**, confirming
  the point above. `ldd` reports no missing libraries.
- `--list-devices` reports three devices: `Vulkan:0` = **NVIDIA RTX 5070 Ti**
  (type `gpu`), `Vulkan:1` = the AMD iGPU, `CPU:0`. So **`gpu` → `--backend
  vulkan --device 0`** and **`cpu` → `--backend cpu`** (no `--device`). This is
  measured, not assumed.
- `--list-loaders` lists `qwen3_tts: tts, clon, vdes` — all three variants are
  compiled into the prebuilt binary.
- `tools/model_manager_v2.py install qwen3_tts_0_6b_customvoice_q8_0 --models-root
  models` downloaded the 1.71 GB GGUF successfully.
- **Real synthesis succeeds on both backends**, 24 kHz mono PCM16 WAV:
  CPU RTF **0.67** (2.3 s wall for 3.4 s audio); Vulkan RTF **0.17** warm
  (0.32 s) but **0.87** on the first run, which pays one-off shader compilation.
  So the GPU path is real and ~7× faster once warm.
- `--language`, `--instruct`, `--seed -1` and `--max-tokens` all accepted.
- The GGUF carries its spec, so the CLI runs **from any working directory** — the
  pack need not ship `model_specs/`.
- Requesting `--backend cuda` on this build fails cleanly: *"CUDA backend
  requested but it is not registered in this build"*.
- **`soundfile` is not installed in InvokeAI's venv.** Using it for WAV read-back
  would add exactly the kind of Python dependency goal 1 removes; the CLI writes
  plain PCM16, which stdlib `wave` + `numpy` reads with zero new dependencies.
- **CLI shape** for CustomVoice:
  ```bash
  audiocpp_cli --task tts --family qwen3_tts \
    --model models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
    --backend cuda --text "..." --speaker Vivian --instruct "Very happy." \
    --out out.wav
  ```
  Relevant options: `--task --family --model --backend --device --text --speaker
  --instruct --language --max-tokens --temperature --top-k --top-p
  --repetition-penalty --do-sample --seed --out --out-dir --metrics`.
  `--request-option voice_id=Vivian` is the newer spelling of `--speaker`.
  `--seed -1` means a fresh random seed (the node's `seed=0` maps onto it).
- **Model packages** are declared in `model_specs/*.json`, e.g.
  `qwen3_tts_0_6b_customvoice_q8_0` (1.71 GB, repo `estebanstifli/audio.cpp-gguf`)
  and `qwen3_tts_1_7b_customvoice_q8_0` (2.82 GB, repo
  `audio-cpp/audio.cpp-gguf`); both are non-gated.
- **The three variants** are the same `qwen3_tts` family and the same 12 Hz
  architecture; they differ only in how the voice is chosen:
  - **CustomVoice** — a packaged speaker id (`--speaker Vivian`) plus an optional
    style `--instruct`. 1.7B and 0.6B.
  - **Base** — voice cloning from a reference WAV (`--voice-ref` plus
    `--reference-text`, or `x_vector_only_mode=true` to drop the transcript).
    1.7B and 0.6B.
  - **VoiceDesign** — the voice is described in words (`--task vdes --instruct
    "A warm adult narrator"`). **1.7B only.**
  Each GGUF is built for exactly one variant (the variant is read from the
  checkpoint's `config.json`), so the selected model decides which CLI arguments
  are valid.

**Implementation details:**

1. **Binary acquisition.** The pack cannot ship a ~234 MB binary in git, so the
   binary is downloaded **when the node pack is imported** into a git-ignored
   `bin/` at the repository root. The download **tracks the latest release**
   (queried from the GitHub releases API), is **Linux only** (Windows and macOS
   are not supported yet), and picks the asset by hardware in this order:
   **NVIDIA → Vulkan → CPU**. A GPU machine gets the `vulkan-portable` asset
   (arch-independent, so it also covers Blackwell, which the `cuda12.8-colab`
   asset does not; **verified working here**); a CPU-only machine gets
   `cpu-portable` (not `cpu`, which is native-CPU-optimised on the CI runner).
   The whole bundle must be unpacked, not just the executable: the CLI needs its
   sibling `libggml*.so` files (`libggml-cpu-*.so` are selected per CPU), and the
   bundle also carries `tools/model_manager_v2.py` and `model_specs/`, which the
   model download needs. The first Vulkan run compiles shaders (RTF 0.87 vs 0.17
   warm). Provisioning is guarded by a **file lock** in `bin/`, so two concurrent
   imports cannot race; a failed download **raises a clear error naming the URL
   and the target path**, with no silent fallback. Crucially, import-time
   provisioning is **non-fatal** (Decision 35): a slow or failed download must
   not block or break InvokeAI's startup, so the import attempt logs a clear
   warning on failure and the error is only raised when a node actually runs.
2. **Model acquisition.** Downloaded with the bundled `tools/model_manager_v2.py`
   (pure Python 3, no third-party packages) or `huggingface_hub` — **not**
   `audiocpp_model_manager`, which the Linux bundles do not ship. The `model`
   dropdown offers **every TTS model of the implemented family** (`qwen3_tts`),
   i.e. all packages `tools/model_manager_v2.py list` reports for the family.
   The model location is **fixed** (`bin/models/`) and only **shown to the user**;
   `model_dir` is no longer an input.
3. **Backend selection.** The node exposes a `backend` dropdown of **`cpu`** and
   **`gpu`** only. Verified on this machine: **`gpu` → `--backend vulkan
   --device 0`** (picks the discrete NVIDIA RTX 5070 Ti, `Vulkan:0`) and
   **`cpu` → `--backend cpu`** (no `--device`). `--device` is not exposed as an
   input; the mapping is fixed.
4. **One node per family, model dropdown.** The node handles the `qwen3_tts`
   family; a `model` dropdown selects one of the family's models, each carrying
   its own description. The selected model decides which settings are shown
   (see 6).
5. **What happens to the vendored tree.** If the CLI replaces the backend,
   `vendor/qwen_tts/`, `utils/qwen_cache.py` and the `librosa`/`soundfile`
   dependencies all go. The `Encode Audio Latents - LTX-2` node is untouched (it
   uses InvokeAI's own models).
6. **Variant-dependent inputs.** The node covers **CustomVoice, Base and
   VoiceDesign**. The selected model's variant enables/disables inputs:
   - **CustomVoice** — `speaker` (9 packaged ids) and optional `instruct`.
   - **Base** — `voice_ref` (reference WAV) and `reference_text` (optional when
     `x_vector_only_mode` is on).
   - **VoiceDesign** — `instruct` (the voice description); no speaker, no
     reference audio.
   Inputs that no longer apply are dropped outright: `dtype` and
   `attn_implementation` (quantisation is baked into the GGUF; there is no
   PyTorch), and `non_streaming_mode` (the CLI is offline by default).
   `max_new_tokens` is renamed to `max_tokens` (CLI `--max-tokens`); `language`
   goes through a mapping table (the dropdown's `Auto`/`English`/… to the CLI's
   language codes); `seed=0` maps to the CLI's `--seed -1` (fresh random seed).
   `model_dir` is **removed as an input** (Decision 34): the model location is
   fixed at `bin/models/` and only surfaced to the user as information.
7. **WAV handoff.** The CLI needs a real file, not a pipe, so it writes into a
   **`wav/` folder at the repository root**; the node **empties that folder at
   the start of every synthesis** before invoking the CLI, then reads the WAV
   back with stdlib `wave` + `numpy` (PCM16, zero new dependencies).

**Work (outline; the open points are settled — see Decisions 19–35):**
- Add `utils/audiocpp.py`: provision the binary into git-ignored `bin/` at pack
  import (latest release, NVIDIA → Vulkan → CPU asset, file-locked, non-fatal
  with a clear warning on failure, the error raised only when a node runs),
  build the argument list, run it, read the WAV back from `wav/` with stdlib
  `wave` + `numpy`, surface errors.
- Rewrite the node to use it; keep the `AudioField` output contract so the
  LTX-2 encode node is unaffected.
- **Rename the node to `qwen3_tts`** (type id `qwen3_tts`, module
  `nodes/qwen3_tts.py`, class `Qwen3TTSInvocation`) and update the codebase
  accordingly: the pack entry point, the example workflow, and the tests. The
  old `qwen3_tts_custom_voice` type id is removed, so workflows saved against it
  no longer resolve.
- Remove the vendored tree and the now-unneeded dependencies.
- Update the README, `NOTICE`, and the example workflow.
- The existing node shall be removed.

- **Verify:** (1) **a real synthesis through `audiocpp_cli`**, asserting non-empty
  24 kHz audio; (2) the `AudioField` contract still feeds the LTX-2 encode node.
- **Branch:** `main`.
- **Commits:** `feat(utils): add the audiocpp_cli backend (provisioning, args, WAV
  read-back)`, `feat(nodes): rename the TTS node to qwen3_tts and drive it through
  audiocpp_cli`, `refactor: remove the vendored Qwen tree and the transformers
  backend`, `docs: document the audiocpp_cli backend`.

## Verification strategy

- Unit tests run with **pytest inside the InvokeAI environment**, so
  `invokeai.*` imports resolve.
- Node tests use **stubs** for the `audiocpp_cli` backend and the LTX-2
  VAE/vocoder (mirroring `tests/backend/ltx2/test_ltx2_audio_conditioning.py`),
  so no GPU, binary or model weights are required.
- The `audiocpp` tests are fully mocked: no network, no binary, no model.
- A real synthesis through `audiocpp_cli` was run by hand on this machine to
  verify the backend end to end (see the verified facts under Task 10 and the
  Outcome).

## Outcome

Tasks 1–10 are implemented, verified and committed on `main`.

| Task | Commit |
| --- | --- |
| 1 — Scaffold | `chore: scaffold node pack repository (layout, requirements, NOTICE)` |
| 2 — Vendor + shim | `feat(vendor): vendor Qwen3-TTS package with transformers-5 compatibility shim` |
| 3 — Model cache | `feat(utils): add Qwen3-TTS model cache with dtype/attention resolution` |
| 4 — Node A | `feat(nodes): add Qwen3 TTS Custom Voice node` |
| 5 — Node B | `feat(nodes): add LTX-2 audio-latent encode node` |
| 6 — Wire-up | `docs: wire up node pack, document usage and installation` |
| 7 — Re-vendor | `fix(vendor): re-vendor from qwen-tts-compat for the transformers-5 runtime fixes` |
| 8 — Model storage | `feat(nodes): store the Qwen3-TTS model under InvokeAI's models directory` |
| 9 — Device input | `feat(nodes): add a device input so the TTS model can run on CPU` |
| 10 — audiocpp | `feat(utils): add the audiocpp_cli backend`; `feat(nodes): rename the TTS node to qwen3_tts`; `refactor: remove the vendored Qwen tree`; `docs: document the audiocpp_cli backend` |

Test suite after Task 10: **64 passed**, with **no skips** — the pack no longer
needs `invokeai` for its own unit tests to be meaningful, and the tests that did
(the vendored-import and real-generation ones) went with the backend. The
`audiocpp` tests are fully mocked: no network, no binary, no model.

**Real synthesis through `audiocpp_cli`** (0.6B CustomVoice Q8_0, this machine):

| Backend | Result |
| --- | --- |
| CPU | 3.44 s of 24 kHz audio, RTF **0.67**, 0 GB VRAM |
| GPU (Vulkan, warm) | 1.92 s of 24 kHz audio, RTF **0.17** (0.87 on the first run, which compiles shaders) |

The GPU path is ~7× faster once warm. The earlier backend's numbers — GPU 4.65 GB
VRAM, CPU float32 with an intermittent NaN — no longer apply: the quantised GGUF
and the C++ runtime replaced them.

### Bugs found and fixed during implementation

These are from Tasks 1–9, on the transformers backend that Task 10 removed. They
are kept because they explain why that backend was replaced.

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
5. The vendored modeling code did not actually run under Transformers 5.x: a real
   generation failed in the talker's attention with
   `Expected key.size(1) == value.size(1)`. The hand-rolled shim covered the
   import-level moves but not the runtime fixes — see Task 7.
6. The fork's `_ensure_inv_freq()` guard only recomputed an **all-zero** RoPE
   `inv_freq` buffer. Under `device_map="cpu"` the buffer is instead denormal
   garbage with NaNs mixed in, so the guard did not fire and sampling failed with
   `probability tensor contains either inf, nan or element < 0`. Fixed in all
   three sites to also recompute a non-finite buffer — see Task 9. The residual
   intermittency is the bug closed by Task 10.
7. The fork imports `pad_token_id_of` but never uses it, reading
   `config.pad_token_id` directly at two sites. The real config carries
   `pad_token_id: null` so it worked there, but a minimal config without it
   raises `AttributeError`. Both sites now use the helper.

### Deviations from the plan

- The vendored copy was upstream `python_qwen3_tts_backend`, not a moving target;
  `cli/` and `__main__.py` were dropped. (Moot after Task 10.)
- `rope_scaling` was left intact rather than nulled when `rope_type == "default"`:
  the talker's `rope_scaling` carries `mrope_section`/`interleaved`, which the
  attention code reads. The shim resolved the missing `"default"` initializer
  instead. (Moot after Task 10.)
- The example workflow does **not** wire `video_output.source_audio`: that input
  muxes a source *clip's* audio back in (it calls `context.videos.get_path` on
  `source_video_name`), and a synthesized waveform has no source clip. The
  `"tts"` sentinel still satisfies the required field on the conditioning object.
- **Task 10 went beyond the plan's outline.** The plan said "the existing node
  shall be removed"; the node was instead renamed to `qwen3_tts` and given a
  model dropdown over the whole family, with variant-driven inputs. The plan's
  `audiocpp_model_manager` model download and its `cuda13.3` Linux binary were
  both wrong for this machine and were replaced (see the verified facts under
  Task 10). The `gpu` backend is Vulkan, not CUDA.

### Known limitations

- **Linux only.** The binary download supports Linux; Windows and macOS are not
  supported yet.
- **Running the tests needs pytest installed by hand.** InvokeAI ships it only as
  a test extra, so a normal install does not include it; the README's Development
  section gives the command.
- **The `gpu` backend is Vulkan, not CUDA.** The only Ubuntu CUDA asset is built
  for compute capabilities 75–90, which does not cover newer cards (an RTX 5070
  Ti is sm_120). The Vulkan build is architecture-independent and was verified
  working here. A CUDA build would have to be compiled from source.
- **A process per request.** The CLI reloads the weights on every synthesis, so
  each run pays the model-load cost; the server would keep them warm. This is
  accepted: it also frees the memory automatically.
- **The first Vulkan run is slower** (RTF 0.87 vs 0.17 warm) because it compiles
  shaders.
- **The default backend is `cpu`**, which uses no VRAM but is markedly slower than
  the GPU. Switch the node's `backend` input to `gpu` for speed when VRAM allows.
- **The model location is fixed** at the pack's `bin/models/`; the node does not
  let you change it, and the models are **not registered with InvokeAI's model
  manager**.
- **The `model` dropdown is a fixed list** mirroring the family's spec, minus
  `qwen3_tts_0_6b_base_speech_decoder_rk3588` (an NPU decoder component, not a
  runnable synthesis). It is not discovered dynamically, so a new upstream
  package needs a code change.
- **The binary download tracks the latest release**, so a future audio.cpp
  release could change the CLI's interface under the pack. The pack pins nothing.
- The example workflow has **not** been validated against a live InvokeAI
  instance; its LTX-2 model fields ship blank because each install assigns its
  own internal model IDs.
