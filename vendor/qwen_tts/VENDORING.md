# Vendored: Qwen3-TTS (`qwen_tts`)

This directory is a copy of the `qwen_tts` package from
[cezarc1/qwen-tts-compat](https://github.com/cezarc1/qwen-tts-compat), an
unofficial fork of [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) that
adds Transformers 5.x support.

- **Upstream:** https://github.com/QwenLM/Qwen3-TTS
- **Fork:** https://github.com/cezarc1/qwen-tts-compat
- **Fork commit:** `eeb92abbabcd6bf416fa2aa08646e2c85fa18c60` (2026-07-25)
- **License:** Apache-2.0 (see the repository `LICENSE` and the pack `NOTICE`)

## Why it is vendored

Upstream `qwen-tts` pins `transformers==4.57.3`, which cannot coexist with
InvokeAI 7.x (`transformers>=5.10.4,<5.11`). The pin is a packaging constraint,
not a runtime one: the vendored modeling code targets Transformers' *internal*
authoring API, and several of those internals moved during the 5.x series.

The fork fixes those moves. Depending on it directly was tried and rejected: its
metadata declares `torchaudio`, `sox`, `onnxruntime` and `einops` as hard
dependencies (so a plain install pulls a torch-mismatched `torchaudio` into
InvokeAI's environment), and installing it with `--no-deps` fails because the
fork imports the 25 Hz tokenizer eagerly. Vendoring lets us keep the fork's
fixes *and* our lazy import, with no third-party runtime dependency.

## What the fork provides

Its `core/_compat.py` spans the Transformers-5 authoring API by introspection
(rather than version comparison), and its modeling code carries the runtime
fixes the upstream tree lacks:

- `_ensure_inv_freq()` on both RoPE classes — `inv_freq` is a non-persistent
  buffer, so under `from_pretrained(device_map=...)` it is initialised on the
  `meta` device and materialises as **zeros**, destroying positional information.
- Causal-mask shape correction in `eager_attention_forward`.
- `position_ids` / cache-offset handling in the talker forward.

## What we changed on top of the fork

Only these; the model logic is the fork's.

1. **`inference/qwen3_tts_tokenizer.py`** — the fork imports the 25 Hz tokenizer
   **eagerly**, which makes `torchaudio`, `sox`, `onnxruntime` and `einops` hard
   requirements. Registration moved into `_register_tokenizers()`, which
   registers the 12 Hz tokenizer always and the 25 Hz one only when its
   dependencies are importable.
2. **`core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py`** —
   `Qwen3TTSTokenizerV2Encoder` no longer assigns `upsample` /
   `decoder_transformer`. The fork still does, which works on Transformers 5.10
   but raises `AttributeError` on 5.23+, where they are read-only properties on
   `MimiModel`.
3. **`cli/` and `__main__.py`** — removed (the Gradio demo is not used).
4. **`_ensure_inv_freq()` (three sites: two in `core/models/modeling_qwen3_tts.py`,
   one in `core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py`)** — the fork's
   guard only recomputes a buffer that is **all zeros**. Under
   `device_map="cpu"` the RoPE `inv_freq` buffer instead comes out as denormal
   garbage with NaNs mixed in (`[2.08e-13, 0.0, 0.0, 0.0, 7.0e-45, 0.0]`), which
   the all-zero test misses; the NaNs reach the logits and sampling then fails
   with `probability tensor contains either inf, nan or element < 0`. The guard
   now also recomputes a **non-finite** buffer, which makes CPU generation work.
5. **`core/models/modeling_qwen3_tts.py`** — the fork imports `pad_token_id_of`
   but never uses it, reading `config.pad_token_id` directly at two sites. Both
   now use the helper. (The real config happens to carry `pad_token_id: null`, so
   it worked there, but a minimal config without it raises `AttributeError`.)

(`core/__init__.py` already imports the 25 Hz names lazily in the fork; that is
kept as-is.)

## Re-syncing

Re-copy the fork at a newer commit and re-apply the changes above.
