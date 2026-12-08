# TTS Node - Community Node for InvokeAI

A community node pack for [InvokeAI](https://github.com/invoke-ai/InvokeAI) that
synthesizes speech with **Qwen3-TTS-12Hz-1.7B-CustomVoice** and turns it into
**LTX-2 audio conditioning latents**.

> **Status:** work in progress. This README is filled in as the nodes land.

## Nodes

| Node | Purpose |
| --- | --- |
| `Qwen3 TTS - Custom Voice` | Text + speaker + style instruction -> 24 kHz mono waveform. |
| `Encode Audio Latents - LTX-2` | Waveform + LTX-2 audio VAE + vocoder -> `LTX2AudioConditioningField`. |

## Installation

The Custom Node Manager clones this repository but does **not** install its
Python dependencies. After installing the pack, run the following inside an
activated InvokeAI environment, from the root of this node pack:

```bash
pip install -r requirements.txt
```

## Compatibility

InvokeAI 7.x pins `transformers>=5.10.4,<5.11`, while upstream `qwen-tts` pins
`transformers==4.57.3`. This pack resolves that conflict by **vendoring** the
Qwen3-TTS package and applying a small introspection-based compatibility shim
(`vendor/qwen_tts/core/_compat.py`) instead of pinning Transformers.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the vendored Apache-2.0
components.
