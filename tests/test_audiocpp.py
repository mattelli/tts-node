"""Tests for the ``audiocpp_cli`` backend.

Everything here is stubbed: no network, no real binary, no model. The tests
cover asset selection, argument building per variant, the WAV read-back, and the
error messages, which is where the logic that can silently go wrong lives.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from utils import audiocpp


# --------------------------------------------------------------------------- #
# Hardware detection and asset selection
# --------------------------------------------------------------------------- #


def test_asset_suffix_is_vulkan_for_nvidia_and_vulkan() -> None:
    assert audiocpp.asset_suffix_for_hardware("nvidia") == audiocpp.ASSET_VULKAN
    assert audiocpp.asset_suffix_for_hardware("vulkan") == audiocpp.ASSET_VULKAN


def test_asset_suffix_is_cpu_for_cpu() -> None:
    assert audiocpp.asset_suffix_for_hardware("cpu") == audiocpp.ASSET_CPU


def test_asset_suffix_rejects_unknown_hardware() -> None:
    with pytest.raises(audiocpp.AudiocppError, match="Unknown hardware class"):
        audiocpp.asset_suffix_for_hardware("quantum")


def test_detect_hardware_prefers_nvidia(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audiocpp, "_has_nvidia", lambda: True)
    monkeypatch.setattr(audiocpp, "_has_vulkan", lambda: True)
    assert audiocpp.detect_hardware() == "nvidia"


def test_detect_hardware_falls_back_to_vulkan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audiocpp, "_has_nvidia", lambda: False)
    monkeypatch.setattr(audiocpp, "_has_vulkan", lambda: True)
    assert audiocpp.detect_hardware() == "vulkan"


def test_detect_hardware_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audiocpp, "_has_nvidia", lambda: False)
    monkeypatch.setattr(audiocpp, "_has_vulkan", lambda: False)
    assert audiocpp.detect_hardware() == "cpu"


# --------------------------------------------------------------------------- #
# Backend mapping
# --------------------------------------------------------------------------- #


def test_gpu_maps_to_vulkan_device_zero() -> None:
    """`gpu` is Vulkan, not CUDA: the Ubuntu CUDA asset does not cover sm_120."""
    assert audiocpp.BACKEND_ARGS["gpu"] == ["--backend", "vulkan", "--device", "0"]


def test_cpu_maps_to_the_cpu_backend() -> None:
    assert audiocpp.BACKEND_ARGS["cpu"] == ["--backend", "cpu"]


# --------------------------------------------------------------------------- #
# Variant and task mapping
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("package_id", "variant"),
    [
        ("qwen3_tts_0_6b_customvoice_q8_0", audiocpp.VARIANT_CUSTOM_VOICE),
        ("qwen3_tts_1_7b_customvoice_bf16", audiocpp.VARIANT_CUSTOM_VOICE),
        ("qwen3_tts_0_6b_base_q8_0", audiocpp.VARIANT_BASE),
        ("qwen3_tts_1_7b_base_safetensors", audiocpp.VARIANT_BASE),
        ("qwen3_tts_1_7b_voicedesign_q8_0", audiocpp.VARIANT_VOICE_DESIGN),
    ],
)
def test_variant_of_package(package_id: str, variant: str) -> None:
    assert audiocpp.variant_of_package(package_id) == variant


def test_variant_of_package_rejects_unknown() -> None:
    with pytest.raises(audiocpp.AudiocppError, match="variant"):
        audiocpp.variant_of_package("qwen3_tts_mystery_q8_0")


def test_voicedesign_uses_the_vdes_task() -> None:
    assert audiocpp.task_for_variant(audiocpp.VARIANT_VOICE_DESIGN) == "vdes"


def test_customvoice_and_base_use_the_tts_task() -> None:
    assert audiocpp.task_for_variant(audiocpp.VARIANT_CUSTOM_VOICE) == "tts"
    assert audiocpp.task_for_variant(audiocpp.VARIANT_BASE) == "tts"


# --------------------------------------------------------------------------- #
# Argument building
# --------------------------------------------------------------------------- #


def _build(variant: str, **overrides: object) -> list[str]:
    kwargs: dict[str, object] = {
        "model_path": Path("/models/m.gguf"),
        "backend": "cpu",
        "text": "Hello.",
        "out_path": Path("/wav/out.wav"),
        "variant": variant,
    }
    kwargs.update(overrides)
    return audiocpp.build_args(**kwargs)  # type: ignore[arg-type]


def test_customvoice_args_include_speaker_and_not_voice_ref() -> None:
    args = _build(audiocpp.VARIANT_CUSTOM_VOICE, speaker="Vivian", instruct="Very happy.")
    assert "--speaker" in args
    assert args[args.index("--speaker") + 1] == "Vivian"
    assert "--instruct" in args
    assert "--voice-ref" not in args


def test_customvoice_without_a_speaker_is_refused() -> None:
    with pytest.raises(audiocpp.AudiocppError, match="needs a speaker"):
        _build(audiocpp.VARIANT_CUSTOM_VOICE)


def test_base_args_include_voice_ref_and_not_speaker() -> None:
    args = _build(
        audiocpp.VARIANT_BASE,
        voice_ref=Path("/ref.wav"),
        reference_text="Some transcript.",
    )
    assert "--voice-ref" in args
    assert args[args.index("--voice-ref") + 1] == "/ref.wav"
    assert "--reference-text" in args
    assert "--speaker" not in args


def test_base_without_a_voice_ref_is_refused() -> None:
    with pytest.raises(audiocpp.AudiocppError, match="reference WAV"):
        _build(audiocpp.VARIANT_BASE)


def test_base_with_x_vector_only_mode_drops_the_transcript() -> None:
    args = _build(audiocpp.VARIANT_BASE, voice_ref=Path("/ref.wav"), x_vector_only_mode=True)
    assert "--reference-text" not in args
    assert "x_vector_only_mode=true" in args


def test_voicedesign_args_use_instruct_and_no_speaker() -> None:
    args = _build(audiocpp.VARIANT_VOICE_DESIGN, instruct="A warm adult narrator")
    assert args[args.index("--task") + 1] == "vdes"
    assert "--instruct" in args
    assert "--speaker" not in args
    assert "--voice-ref" not in args


def test_base_ignores_instruct() -> None:
    """`instruct` is a style/design field; Base clones from audio and has no use for it."""
    args = _build(audiocpp.VARIANT_BASE, voice_ref=Path("/ref.wav"), instruct="Speak angrily.")
    assert "--instruct" not in args


def test_seed_zero_maps_to_minus_one() -> None:
    args = _build(audiocpp.VARIANT_CUSTOM_VOICE, speaker="Vivian", seed=0)
    assert args[args.index("--seed") + 1] == "-1"


def test_a_nonzero_seed_is_passed_through() -> None:
    args = _build(audiocpp.VARIANT_CUSTOM_VOICE, speaker="Vivian", seed=1234)
    assert args[args.index("--seed") + 1] == "1234"


def test_unknown_backend_is_refused() -> None:
    with pytest.raises(audiocpp.AudiocppError, match="Unknown backend"):
        _build(audiocpp.VARIANT_CUSTOM_VOICE, backend="tpu", speaker="Vivian")


def test_optional_generation_parameters_are_forwarded() -> None:
    args = _build(
        audiocpp.VARIANT_CUSTOM_VOICE,
        speaker="Vivian",
        max_tokens=256,
        temperature=0.9,
        top_p=0.95,
        top_k=50,
        repetition_penalty=1.05,
        do_sample=True,
        language="de",
    )
    assert args[args.index("--max-tokens") + 1] == "256"
    assert args[args.index("--temperature") + 1] == "0.9"
    assert args[args.index("--top-p") + 1] == "0.95"
    assert args[args.index("--top-k") + 1] == "50"
    assert args[args.index("--repetition-penalty") + 1] == "1.05"
    assert args[args.index("--language") + 1] == "de"
    assert "do_sample=true" in args


def test_omitted_parameters_are_not_emitted() -> None:
    args = _build(audiocpp.VARIANT_CUSTOM_VOICE, speaker="Vivian")
    for flag in ("--max-tokens", "--temperature", "--top-p", "--top-k", "--repetition-penalty", "--seed"):
        assert flag not in args


def test_the_family_and_model_are_always_present() -> None:
    args = _build(audiocpp.VARIANT_CUSTOM_VOICE, speaker="Vivian")
    assert args[args.index("--family") + 1] == audiocpp.FAMILY
    assert args[args.index("--model") + 1] == "/models/m.gguf"


# --------------------------------------------------------------------------- #
# WAV read-back
# --------------------------------------------------------------------------- #


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 24000, channels: int = 1) -> None:
    """Write 16-bit PCM, the format the CLI produces."""
    data = np.clip(samples, -1.0, 1.0)
    if channels > 1:
        interleaved = data.T.reshape(-1)
    else:
        interleaved = data.reshape(-1)
    pcm = (interleaved * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def test_read_wav_returns_channel_first_float32(tmp_path: Path) -> None:
    original = np.linspace(-0.5, 0.5, 100, dtype=np.float32)
    path = tmp_path / "a.wav"
    _write_wav(path, original)

    waveform, sample_rate = audiocpp.read_wav(path)

    assert sample_rate == 24000
    assert waveform.dtype == np.float32
    assert waveform.shape == (1, 100)
    assert np.allclose(waveform[0], original, atol=1e-4)


def test_read_wav_keeps_stereo_channels_separate(tmp_path: Path) -> None:
    left = np.linspace(-0.5, 0.5, 50, dtype=np.float32)
    right = np.linspace(0.5, -0.5, 50, dtype=np.float32)
    path = tmp_path / "s.wav"
    _write_wav(path, np.stack([left, right]), channels=2)

    waveform, _ = audiocpp.read_wav(path)

    assert waveform.shape == (2, 50)
    assert np.allclose(waveform[0], left, atol=1e-4)
    assert np.allclose(waveform[1], right, atol=1e-4)


def test_read_wav_names_the_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.wav"
    with pytest.raises(audiocpp.AudiocppError, match=str(missing)):
        audiocpp.read_wav(missing)


def test_clear_wav_dir_empties_the_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audiocpp, "WAV_DIR", tmp_path)
    (tmp_path / "stale.wav").write_bytes(b"old")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.wav").write_bytes(b"old")

    audiocpp.clear_wav_dir()

    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# Model spec parsing
# --------------------------------------------------------------------------- #


def _spec(tmp_path: Path, packages: list[dict]) -> Path:
    path = tmp_path / "qwen3_tts.json"
    path.write_text(json.dumps({"family": "qwen3_tts", "packages": packages}))
    return path


def test_family_packages_reads_the_spec(tmp_path: Path) -> None:
    spec = _spec(tmp_path, [{"id": "a"}, {"id": "b"}])
    assert [p["id"] for p in audiocpp.family_packages(spec)] == ["a", "b"]


def test_family_packages_names_a_missing_spec(tmp_path: Path) -> None:
    with pytest.raises(audiocpp.AudiocppError, match="missing"):
        audiocpp.family_packages(tmp_path / "absent.json")


def test_model_path_for_a_gguf_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audiocpp, "MODELS_DIR", tmp_path / "models")
    spec = _spec(
        tmp_path,
        [{"id": "p", "format": "gguf", "files": ["Dir/m.gguf"], "target_directory": "Dir"}],
    )
    assert audiocpp.model_path_for_package("p", spec) == tmp_path / "models" / "Dir" / "m.gguf"


def test_model_path_for_a_safetensors_package_is_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audiocpp, "MODELS_DIR", tmp_path / "models")
    spec = _spec(
        tmp_path,
        [{"id": "p", "format": "safetensors", "files": ["config.json"], "target_directory": "Dir"}],
    )
    assert audiocpp.model_path_for_package("p", spec) == tmp_path / "models" / "Dir"


def test_model_path_for_an_unknown_package_is_refused(tmp_path: Path) -> None:
    spec = _spec(tmp_path, [{"id": "p", "format": "gguf", "files": ["m.gguf"]}])
    with pytest.raises(audiocpp.AudiocppError, match="Unknown package"):
        audiocpp.model_path_for_package("q", spec)


# --------------------------------------------------------------------------- #
# Provisioning
# --------------------------------------------------------------------------- #


def test_provision_binary_returns_early_when_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = tmp_path / "audiocpp_cli"
    cli.write_text("#!/bin/sh\n")
    monkeypatch.setattr(audiocpp, "CLI_PATH", cli)

    def _boom() -> tuple[str, dict[str, str]]:
        raise AssertionError("must not query the network when the CLI is present")

    monkeypatch.setattr(audiocpp, "latest_release", _boom)
    assert audiocpp.provision_binary() == cli


def test_provision_binary_names_a_missing_asset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audiocpp, "CLI_PATH", tmp_path / "audiocpp_cli")
    monkeypatch.setattr(audiocpp, "BIN_DIR", tmp_path)
    monkeypatch.setattr(audiocpp, "LOCK_PATH", tmp_path / ".lock")
    monkeypatch.setattr(audiocpp, "detect_hardware", lambda: "cpu")
    monkeypatch.setattr(audiocpp, "latest_release", lambda: ("v9.9.9", {"other.tar.gz": "http://x"}))

    with pytest.raises(audiocpp.AudiocppError, match="no asset named"):
        audiocpp.provision_binary()


def test_provision_at_import_never_raises(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Import-time provisioning must not break InvokeAI's startup."""

    def _boom(*, force: bool = False) -> Path:
        raise audiocpp.AudiocppError("no network")

    monkeypatch.setattr(audiocpp, "provision_binary", _boom)
    with caplog.at_level("WARNING"):
        audiocpp.provision_at_import()
    assert "audiocpp_cli is not available yet" in caplog.text


def test_download_error_names_the_url_and_destination(tmp_path: Path) -> None:
    url = "https://example.invalid/missing.tar.gz"
    destination = tmp_path / "out.tar.gz"
    with pytest.raises(audiocpp.AudiocppError) as excinfo:
        audiocpp._download(url, destination)
    assert url in str(excinfo.value)
    assert str(destination) in str(excinfo.value)
