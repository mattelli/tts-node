"""TTS Node - Community Node for InvokeAI.

This is the node pack's entry point. InvokeAI requires an ``__init__.py`` at the
repository root, and only invocation classes imported here are registered.
"""

from .nodes.ltx2_encode_audio import LTX2EncodeAudioInvocation
from .nodes.qwen3_tts_custom_voice import Qwen3TTSCustomVoiceInvocation

__all__ = [
    "Qwen3TTSCustomVoiceInvocation",
    "LTX2EncodeAudioInvocation",
]
