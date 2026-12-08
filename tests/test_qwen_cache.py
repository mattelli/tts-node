"""Tests for the Qwen3-TTS model cache and model-directory resolution.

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


@pytest.fixture(autouse=True)
def _no_model_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the cache tests off the network.

    Inside InvokeAI, ``default_model_dir()`` resolves to a real directory, so a
    test that loads ``"some/repo"`` would try to download it. These tests are
    about the cache, not the download, so the resolution is neutralised; the
    resolution itself is covered by the model-directory tests below.
    """
    monkeypatch.setattr(qwen_cache, "default_model_dir", lambda: None)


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


def test_resolve_dtype_for_device_forces_float32_on_cpu() -> None:
    """torch.multinomial does not support bfloat16 on CPU, so a CPU load must be
    float32 whatever was asked for."""
    assert qwen_cache.resolve_dtype_for_device("bfloat16", "cpu") is torch.float32
    assert qwen_cache.resolve_dtype_for_device("float16", "cpu") is torch.float32
    assert qwen_cache.resolve_dtype_for_device("float32", "cpu") is torch.float32


def test_resolve_dtype_for_device_honours_the_dtype_on_gpu() -> None:
    assert qwen_cache.resolve_dtype_for_device("bfloat16", "cuda:0") is torch.bfloat16
    assert qwen_cache.resolve_dtype_for_device("float16", "cuda:0") is torch.float16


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
        "some/repo", dtype="bfloat16", attn_implementation="flash_attention_2", device="cuda:0", loader=loader
    )

    _, kwargs = loader.calls[0]
    assert kwargs["device_map"] == "cuda:0"
    assert kwargs["dtype"] is torch.bfloat16
    assert kwargs["attn_implementation"] == "sdpa"


def test_clear_cache_forces_a_reload() -> None:
    loader = _RecordingLoader()
    first = qwen_cache.load_model("some/repo", dtype="float32", device="cpu", loader=loader)
    qwen_cache.clear_cache()
    second = qwen_cache.load_model("some/repo", dtype="float32", device="cpu", loader=loader)

    assert first is not second
    assert len(loader.calls) == 2


# --- model-directory resolution (Task 8) ---------------------------------------


def test_resolve_model_dir_prefers_an_explicit_directory() -> None:
    assert qwen_cache.resolve_model_dir("/some/where") == "/some/where"


def test_resolve_model_dir_falls_back_to_invokeais_models_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen_cache, "default_model_dir", lambda: "/models/qwen3-tts")
    assert qwen_cache.resolve_model_dir(None) == "/models/qwen3-tts"
    assert qwen_cache.resolve_model_dir("") == "/models/qwen3-tts"


def test_default_model_dir_is_under_invokeais_models_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default destination is `<models_path>/qwen3-tts`."""
    import sys
    import types
    from pathlib import Path

    # Bypass the autouse fixture: this test is about the real resolution.
    monkeypatch.undo()
    monkeypatch.setattr(qwen_cache, "default_model_dir", qwen_cache.default_model_dir, raising=False)

    fake_config = types.ModuleType("invokeai.app.services.config.config_default")

    class _Config:
        models_path = Path("/home/user/Invoke/models")

    fake_config.InvokeAIAppConfig = _Config
    monkeypatch.setitem(sys.modules, "invokeai.app.services.config.config_default", fake_config)

    assert qwen_cache.default_model_dir() == "/home/user/Invoke/models/qwen3-tts"


def test_default_model_dir_is_none_without_invokeai(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outside InvokeAI the config import fails, so the HF cache is used."""
    import sys

    monkeypatch.undo()
    monkeypatch.setattr(qwen_cache, "default_model_dir", qwen_cache.default_model_dir, raising=False)
    monkeypatch.setitem(sys.modules, "invokeai.app.services.config.config_default", None)
    assert qwen_cache.default_model_dir() is None


def test_a_local_model_path_is_used_as_is(tmp_path) -> None:
    """Decision 12: an explicit local directory always wins over model_dir."""
    local = tmp_path / "my-model"
    local.mkdir()
    assert qwen_cache.ensure_model(str(local), "/some/other/dir") == str(local)


def test_a_repo_id_is_downloaded_into_model_dir(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A repo id is fetched into `<model_dir>/<repo-name>` and that path is returned."""
    import huggingface_hub

    calls: list[dict] = []

    def _fake_snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)

    result = qwen_cache.ensure_model("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", str(tmp_path))
    assert result == str(tmp_path / "Qwen3-TTS-12Hz-1.7B-CustomVoice")
    assert calls[0]["repo_id"] == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert calls[0]["local_dir"] == result


def test_an_already_downloaded_model_is_not_downloaded_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A second run reuses the directory rather than re-fetching it."""
    import huggingface_hub

    existing = tmp_path / "Qwen3-TTS-12Hz-1.7B-CustomVoice"
    existing.mkdir()

    def _fail(**kwargs: object) -> str:
        raise AssertionError("snapshot_download should not be called for an existing directory")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fail)

    assert qwen_cache.ensure_model("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", str(tmp_path)) == str(existing)


def test_ensure_model_without_a_model_dir_returns_the_repo_id() -> None:
    """With no model_dir the repo id passes through, so the HF cache is used."""
    assert qwen_cache.ensure_model("some/repo", None) == "some/repo"


def test_load_model_loads_from_the_resolved_path(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The loader receives the resolved local path, not the repo id."""
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: str(tmp_path))
    loader = _RecordingLoader()

    qwen_cache.load_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        dtype="float32",
        device="cpu",
        model_dir=str(tmp_path),
        loader=loader,
    )

    loaded_path, _ = loader.calls[0]
    assert loaded_path == str(tmp_path / "Qwen3-TTS-12Hz-1.7B-CustomVoice")


# --- device selection (Task 9) -------------------------------------------------


def test_load_model_passes_the_requested_device_to_the_loader() -> None:
    loader = _RecordingLoader()
    qwen_cache.load_model("some/repo", dtype="float32", device="cuda:1", loader=loader)

    _, kwargs = loader.calls[0]
    assert kwargs["device_map"] == "cuda:1"


def test_load_model_forces_float32_on_cpu() -> None:
    """A CPU load must not keep bfloat16, which sampling cannot use there."""
    loader = _RecordingLoader()
    qwen_cache.load_model("some/repo", dtype="bfloat16", device="cpu", loader=loader)

    _, kwargs = loader.calls[0]
    assert kwargs["dtype"] is torch.float32


def test_load_model_caches_cpu_and_gpu_loads_separately() -> None:
    """The cache key includes the device, so a CPU and a GPU copy coexist."""
    loader = _RecordingLoader()
    cpu = qwen_cache.load_model("some/repo", dtype="float32", device="cpu", loader=loader)
    gpu = qwen_cache.load_model("some/repo", dtype="float32", device="cuda:0", loader=loader)
    cpu_again = qwen_cache.load_model("some/repo", dtype="float32", device="cpu", loader=loader)

    assert cpu is not gpu
    assert cpu is cpu_again
    assert len(loader.calls) == 2
