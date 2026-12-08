# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The Qwen3-TTS core models and tokenizers.

The 12 Hz tokenizer is imported eagerly: it is what the CustomVoice model uses,
and it needs only numpy, torch and transformers.

The 25 Hz tokenizer is imported *lazily* (PEP 562). It is the voice-clone path
(Base / VoiceDesign), and its modeling module pulls in torchaudio, sox,
onnxruntime and einops. Importing it eagerly would make those hard requirements
of the CustomVoice node, which does not use it. Accessing either name still
works exactly as before -- the import simply happens on first use.
"""

import importlib
from typing import Any

from .tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Config
from .tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model

# name -> (submodule, attribute). Imported on first access, then cached in globals.
_LAZY_25HZ = {
    "Qwen3TTSTokenizerV1Config": (
        ".tokenizer_25hz.configuration_qwen3_tts_tokenizer_v1",
        "Qwen3TTSTokenizerV1Config",
    ),
    "Qwen3TTSTokenizerV1Model": (
        ".tokenizer_25hz.modeling_qwen3_tts_tokenizer_v1",
        "Qwen3TTSTokenizerV1Model",
    ),
}

__all__ = [
    "Qwen3TTSTokenizerV1Config",
    "Qwen3TTSTokenizerV1Model",
    "Qwen3TTSTokenizerV2Config",
    "Qwen3TTSTokenizerV2Model",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_25HZ:
        submodule, attribute = _LAZY_25HZ[name]
        module = importlib.import_module(submodule, __name__)
        value = getattr(module, attribute)
        globals()[name] = value  # cache, so later accesses skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
