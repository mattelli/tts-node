# Vendored: Qwen3-TTS (`qwen_tts`)

This directory is a copy of the `qwen_tts` package from
[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), vendored so the node
pack can run it on InvokeAI 7.x's Transformers.

- **Upstream:** https://github.com/QwenLM/Qwen3-TTS
- **Commit:** `022e286b98fbec7e1e916cb940cdf532cd9f488e` (2026-03-17)
- **License:** Apache-2.0 (see the repository `LICENSE` and the pack `NOTICE`)

## Why it is vendored

Upstream `qwen-tts` pins `transformers==4.57.3`, which cannot coexist with
InvokeAI 7.x (`transformers>=5.10.4,<5.11`). The pin is a packaging constraint,
not a runtime one: the vendored modeling code targets Transformers' *internal*
authoring API, and several of those internals moved during the 5.x series.

## What was changed

Only the compatibility surface was touched; the model logic is upstream's.

1. **`core/_compat.py`** (new) — introspection-based shims for the internals that
   moved: `check_model_inputs` -> `merge_with_config_defaults`, the removed
   `"default"` RoPE initializer, `create_causal_mask`'s renamed/removed
   parameters, and the removed `PretrainedConfig.pad_token_id` default.
2. **`core/models/modeling_qwen3_tts.py`** — imports the mask builders, RoPE
   initializer and padding-id helper from `_compat` instead of Transformers.
3. **`core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py`** — same import
   changes; `Qwen3TTSTokenizerV2Encoder` no longer assigns `upsample` /
   `decoder_transformer`, which became read-only properties on `MimiModel`.
4. **`core/__init__.py`** — the 25 Hz tokenizer is imported lazily (PEP 562).
   Its modeling module needs `torchaudio`, `sox`, `onnxruntime` and `einops`,
   which the 12 Hz CustomVoice path does not use; importing it eagerly would make
   those hard requirements of the CustomVoice node.
5. **`inference/qwen3_tts_tokenizer.py`** — registration of the 25 Hz tokenizer
   moved into `_register_tokenizers()`, which skips it when its dependencies are
   not importable. The 12 Hz tokenizer is always registered.
6. **`cli/` and `__main__.py`** — removed (the Gradio demo is not used).

## Re-syncing

Re-copy upstream and re-apply the changes above when upstream ships its own
Transformers 5.x support.
