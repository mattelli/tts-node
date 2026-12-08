"""Tests for the Qwen3-TTS model cache.

These use a stubbed loader, so they need neither the vendored package's runtime
dependencies nor a GPU and run anywhere.
"""

from __future__ import annotations

import pytest
import torch

from utils import qwen_cache


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    qwen_cache.clear_cache()
    yield
    qwen_cache.clear_cache()


class _RecordingLoader:
    """A loader that records its calls and returns a distinct object each time."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, model_path: str, **kwargs: object) -> object:
        self.calls.append((model_path, kwargs))
        return object()


def test_resolve_dtype_maps_names() -> None:
    assert qwen_cache.resolve_dtype("bfloat16") is torch.bfloat16
    assert qwen_cache.resolve_dtype("float16") is torch.float16
    assert qwen_cache.resolve_dtype("float32") is torch.float32


def test_resolve_dtype_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unsupported dtype"):
        qwen_cache.resolve_dtype("int8")


def test_resolve_attn_downgrades_flash_attention_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen_cache, "flash_attn_available", lambda: False)
    assert qwen_cache.resolve_attn_implementation("flash_attention_2") == "sdpa"


def test_resolve_attn_keeps_flash_attention_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen_cache, "flash_attn_available", lambda: True)
    assert qwen_cache.resolve_attn_implementation("flash_attention_2") == "flash_attention_2"


def test_resolve_attn_leaves_other_backends_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen_cache, "flash_attn_available", lambda: False)
    assert qwen_cache.resolve_attn_implementation("sdpa") == "sdpa"
    assert qwen_cache.resolve_attn_implementation("eager") == "eager"


def test_load_model_caches_by_key() -> None:
    loader = _RecordingLoader()
    first = qwen_cache.load_model("some/repo", dtype="float32", device="cpu", loader=loader)
    second = qwen_cache.load_model("some/repo", dtype="float32", device="cpu", loader=loader)

    assert first is second
    assert len(loader.calls) == 1


def test_load_model_reloads_when_settings_differ() -> None:
    loader = _RecordingLoader()
    a = qwen_cache.load_model("some/repo", dtype="float32", device="cpu", loader=loader)
    b = qwen_cache.load_model("some/repo", dtype="float16", device="cpu", loader=loader)

    assert a is not b
    assert len(loader.calls) == 2


def test_load_model_passes_resolved_kwargs_to_the_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen_cache, "flash_attn_available", lambda: False)
    loader = _RecordingLoader()
    qwen_cache.load_model(
        "some/repo", dtype="bfloat16", attn_implementation="flash_attention_2", device="cpu", loader=loader
    )

    _, kwargs = loader.calls[0]
    assert kwargs["device_map"] == "cpu"
    assert kwargs["dtype"] is torch.bfloat16
    assert kwargs["attn_implementation"] == "sdpa"


def test_clear_cache_forces_a_reload() -> None:
    loader = _RecordingLoader()
    first = qwen_cache.load_model("some/repo", dtype="float32", device="cpu", loader=loader)
    qwen_cache.clear_cache()
    second = qwen_cache.load_model("some/repo", dtype="float32", device="cpu", loader=loader)

    assert first is not second
    assert len(loader.calls) == 2
