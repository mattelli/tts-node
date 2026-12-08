"""TTS Node - Community Node for InvokeAI.

This is the node pack's entry point. InvokeAI requires an ``__init__.py`` at the
repository root, and only invocation classes imported here are registered.

Importing this module also provisions the ``audiocpp_cli`` binary the TTS node
shells out to: the download is attempted here, at pack import, so the first
synthesis does not have to wait for it. The attempt is deliberately non-fatal --
InvokeAI imports the pack during startup, so a slow or failed download must not
block or break the launch; a failure is logged and raised later, when the node
actually runs.
"""

from .utils import audiocpp
from .nodes.ltx2_encode_audio import LTX2EncodeAudioInvocation
from .nodes.qwen3_tts import Qwen3TTSInvocation

# Attempt the binary download now (non-fatal; see the module docstring).
audiocpp.provision_at_import()

__all__ = [
    "Qwen3TTSInvocation",
    "LTX2EncodeAudioInvocation",
]
