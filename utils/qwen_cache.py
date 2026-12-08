"""Module-level cache for the Qwen3-TTS model.

Loading the 1.7B model is expensive, and an InvokeAI workflow may run the TTS
node many times with the same settings. The model is therefore loaded once per
``(model_path, dtype, attention, device)`` combination and reused.

The module also resolves *where* a repo id is downloaded: by default into
InvokeAI's models directory (``<models_path>/qwen3-tts``) rather than the user's
Hugging Face home cache, so the model is visible to InvokeAI's disk management.
A local ``model_path`` is used as-is.

Nothing here imports the vendored Qwen package or InvokeAI at module scope, so
the cache can be imported (and unit-tested) without either; the heavy imports
happen lazily inside the functions that need them.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

import torch

# The loader signature the cache expects: `loader(model_path, **kwargs) -> model`.
Loader = Callable[..., Any]

_MODEL_CACHE: dict[tuple[str, str, str, str], Any] = {}
_CACHE_LOCK = threading.Lock()

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_dtype(name: str) -> torch.dtype:
    """Map a dtype name to a ``torch.dtype``.

    Raises:
        ValueError: If the name is not one of the supported dtypes.
    """
    try:
        return _DTYPE_BY_NAME[name]
    except KeyError:
        supported = ", ".join(sorted(_DTYPE_BY_NAME))
        raise ValueError(f"Unsupported dtype {name!r}; expected one of: {supported}.") from None


def resolve_dtype_for_device(name: str, device: str) -> torch.dtype:
    """The dtype to load with, forced to ``float32`` on CPU.

    ``torch.multinomial`` does not support bfloat16 on CPU, so sampling fails
    outright with the model's default precision. CPU loads therefore use float32
    regardless of what was asked for.
    """
    if device == "cpu":
        return torch.float32
    return resolve_dtype(name)


def flash_attn_available() -> bool:
    """Whether FlashAttention 2 can be used in this environment.

    Kept as a module-level function so tests can substitute it.
    """
    try:
        from transformers.utils import is_flash_attn_2_available

        return bool(is_flash_attn_2_available())
    except Exception:
        return False


def resolve_attn_implementation(requested: str) -> str:
    """Downgrade ``flash_attention_2`` to ``sdpa`` when flash-attn is not installed.

    Qwen recommends FlashAttention 2, but it needs a compatible GPU and a
    separately installed ``flash-attn`` wheel. Falling back to ``sdpa`` keeps the
    node usable everywhere rather than failing at load time.
    """
    if requested == "flash_attention_2" and not flash_attn_available():
        return "sdpa"
    return requested


def default_device() -> str:
    """The device to load the model onto.

    Prefers InvokeAI's own device selection (which is session-aware on
    multi-GPU machines), falling back to CUDA when available and CPU otherwise.
    """
    try:
        from invokeai.backend.util.devices import TorchDevice

        return str(TorchDevice.choose_torch_device())
    except Exception:
        pass
    return "cuda" if torch.cuda.is_available() else "cpu"


def _default_loader(model_path: str, **kwargs: Any) -> Any:
    """Load the vendored ``Qwen3TTSModel``. Imported lazily: it needs the runtime deps."""
    from ..vendor.qwen_tts import Qwen3TTSModel

    return Qwen3TTSModel.from_pretrained(model_path, **kwargs)


def default_model_dir() -> str | None:
    """InvokeAI's models directory, under which this pack stores its models.

    Returns ``<models_path>/qwen3-tts``, or ``None`` when InvokeAI's config is not
    available (outside InvokeAI, or a config that cannot be read). The caller
    falls back to the Hugging Face cache in that case.
    """
    try:
        from invokeai.app.services.config.config_default import InvokeAIAppConfig

        models_path = InvokeAIAppConfig().models_path
    except Exception:
        return None
    return str(models_path / "qwen3-tts")


def resolve_model_dir(model_dir: str | None) -> str | None:
    """The directory to download the model into, or ``None`` to use the HF cache.

    An explicit ``model_dir`` wins; otherwise InvokeAI's models directory is used.
    """
    if model_dir:
        return model_dir
    return default_model_dir()


def _is_local_dir(model_path: str) -> bool:
    """Whether ``model_path`` names an existing directory rather than a repo id."""
    from pathlib import Path

    return Path(model_path).is_dir()


def ensure_model(model_path: str, model_dir: str | None) -> str:
    """Return the path to load ``model_path`` from, downloading it first if needed.

    A local directory is returned unchanged (decision 12: an explicit local path
    always wins). A repo id is downloaded into ``model_dir`` -- a plain directory
    rather than the content-addressed HF cache -- and the local path is returned.
    When ``model_dir`` is ``None`` the repo id is returned unchanged, so
    ``from_pretrained`` uses the Hugging Face cache as before.
    """
    if _is_local_dir(model_path) or not model_dir:
        return model_path

    from pathlib import Path

    from huggingface_hub import snapshot_download

    # The repo id's last segment names the model, e.g.
    # "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice" -> "Qwen3-TTS-12Hz-1.7B-CustomVoice".
    destination = Path(model_dir) / model_path.rstrip("/").split("/")[-1]
    if not destination.exists():
        snapshot_download(repo_id=model_path, local_dir=str(destination))
    return str(destination)


def load_model(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    attn_implementation: str = "flash_attention_2",
    device: str | None = None,
    model_dir: str | None = None,
    loader: Loader | None = None,
) -> Any:
    """Return a cached Qwen3-TTS model, loading it on first use.

    Args:
        model_path: A Hugging Face repo id or a local directory.
        dtype: One of ``bfloat16``, ``float16``, ``float32``. Forced to
            ``float32`` on CPU, where bfloat16 sampling is unsupported.
        attn_implementation: The requested attention backend; ``flash_attention_2``
            degrades to ``sdpa`` when flash-attn is unavailable.
        device: The device to load onto (``"cpu"`` or ``"cuda:N"``); resolved by
            :func:`default_device` when omitted.
        model_dir: Where to download a repo id. Defaults to InvokeAI's models
            directory (``<models_path>/qwen3-tts``); a local ``model_path`` is used
            as-is.
        loader: Override the loader (used by tests). Defaults to the vendored model.

    Returns:
        The loaded model, shared across calls with the same settings.
    """
    resolved_device = device or default_device()
    torch_dtype = resolve_dtype_for_device(dtype, resolved_device)
    attn = resolve_attn_implementation(attn_implementation)
    resolved_path = ensure_model(model_path, resolve_model_dir(model_dir))

    key = (resolved_path, dtype, attn, resolved_device)
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached

        load = loader or _default_loader
        model = load(resolved_path, device_map=resolved_device, dtype=torch_dtype, attn_implementation=attn)
        _MODEL_CACHE[key] = model
        return model


def clear_cache() -> None:
    """Drop every cached model. Intended for tests and for freeing VRAM."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
