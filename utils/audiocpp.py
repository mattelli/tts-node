"""The ``audiocpp_cli`` backend for the TTS node pack.

This module replaces the old transformers backend: instead of loading the model
in Python, the node shells out to ``audiocpp_cli`` from
[audio.cpp](https://github.com/0xShug0/audio.cpp), a standalone C++ binary. That
is what lets the pack stop touching InvokeAI's Python environment.

It does four things:

1. **Provisions the binary.** The ~234 MB bundle cannot live in git, so it is
   downloaded from the latest GitHub release into a git-ignored ``bin/`` at the
   repository root, and unpacked there. The asset is chosen from the hardware
   present (NVIDIA, then Vulkan, else CPU). Provisioning is guarded by a file
   lock so two concurrent imports cannot race. The whole bundle is unpacked, not
   just the executable: the CLI needs its sibling ``libggml*.so`` files, and the
   bundle also carries ``tools/model_manager_v2.py`` and ``model_specs/``, which
   the model download uses.
2. **Provisions a model.** The selected package's GGUF is downloaded with the
   bundled ``tools/model_manager_v2.py`` (pure Python 3, no third-party packages)
   into ``bin/models/``.
3. **Builds the argument list** for the selected variant (CustomVoice, Base or
   VoiceDesign) and runs the CLI.
4. **Reads the WAV back** with the stdlib ``wave`` module plus ``numpy`` — no
   ``soundfile``, which is not in InvokeAI's venv and would re-add exactly the
   Python dependency this module exists to remove.

Nothing here imports InvokeAI, so the module can be imported and unit-tested
without it.
"""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
import subprocess
import tempfile
import urllib.request
import wave
from pathlib import Path
from typing import Any, Iterator

import numpy as np

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

#: Repository root (this file is ``<root>/utils/audiocpp.py``).
REPO_ROOT = Path(__file__).resolve().parent.parent

#: Where the downloaded binary bundle and its models live. Git-ignored.
BIN_DIR = REPO_ROOT / "bin"

#: Where the CLI writes its WAV. Git-ignored, and emptied before every run.
WAV_DIR = REPO_ROOT / "wav"

#: The models root handed to ``model_manager_v2.py``.
MODELS_DIR = BIN_DIR / "models"

#: The CLI executable inside the bundle.
CLI_PATH = BIN_DIR / "audiocpp_cli"

#: The model downloader that ships inside the bundle.
MODEL_MANAGER = BIN_DIR / "tools" / "model_manager_v2.py"

#: The provisioning lock file.
LOCK_PATH = BIN_DIR / ".provision.lock"

#: The fixed name the CLI writes to inside :data:`WAV_DIR`.
WAV_PATH = WAV_DIR / "out.wav"

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: The audio.cpp family this node pack implements.
FAMILY = "qwen3_tts"

#: The GitHub endpoint used to find the latest release.
RELEASES_API = "https://api.github.com/repos/0xShug0/audio.cpp/releases/latest"

#: The asset suffixes this pack knows how to run. Both are Linux x64; Windows
#: and macOS are not supported yet.
ASSET_VULKAN = "bin-ubuntu-x64-vulkan-portable"
ASSET_CPU = "bin-ubuntu-x64-cpu-portable"

#: The node's ``backend`` dropdown value -> the CLI's ``--backend`` arguments.
#:
#: ``gpu`` maps to Vulkan, not CUDA: the only Ubuntu CUDA asset is built for
#: compute capabilities 75..90 and this pack targets cards that may be newer
#: (an RTX 5070 Ti is sm_120), whereas the Vulkan build is architecture
#: independent. Device 0 is the discrete GPU on the machines tested.
BACKEND_ARGS: dict[str, list[str]] = {
    "cpu": ["--backend", "cpu"],
    "gpu": ["--backend", "vulkan", "--device", "0"],
}

#: The node's ``language`` dropdown value -> the CLI's ``--language`` code.
#: ``Auto`` is an empty string, which the CLI treats as "infer".
LANGUAGE_CODES: dict[str, str] = {
    "Auto": "",
    "Chinese": "zh",
    "English": "en",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Spanish": "es",
    "Japanese": "ja",
    "Korean": "ko",
    "French": "fr",
    "Russian": "ru",
}

#: The variant of each model package, derived from its id. The variant decides
#: which CLI task and which inputs apply.
VARIANT_CUSTOM_VOICE = "customvoice"
VARIANT_BASE = "base"
VARIANT_VOICE_DESIGN = "voicedesign"


class AudiocppError(RuntimeError):
    """Raised when the ``audiocpp_cli`` backend cannot be provisioned or run."""


# --------------------------------------------------------------------------- #
# Hardware detection and asset selection
# --------------------------------------------------------------------------- #


def _has_nvidia() -> bool:
    """Whether an NVIDIA GPU is present.

    ``nvidia-smi`` is the cheapest reliable probe: it exists only when the
    driver is installed, and ``-L`` lists the GPUs without loading a model.
    """
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and b"GPU" in result.stdout


def _has_vulkan() -> bool:
    """Whether a Vulkan driver is present.

    A registered ICD is enough: the loader only needs one to expose a device.
    """
    icd_dir = Path("/usr/share/vulkan/icd.d")
    if icd_dir.is_dir() and any(icd_dir.glob("*.json")):
        return True
    return shutil.which("vulkaninfo") is not None


def detect_hardware() -> str:
    """The hardware class to pick an asset for: ``nvidia``, ``vulkan`` or ``cpu``.

    The order is NVIDIA, then Vulkan, else CPU. NVIDIA and Vulkan both resolve
    to the Vulkan asset (see :data:`BACKEND_ARGS`); the distinction is kept so
    the choice is visible in logs and in tests.
    """
    if _has_nvidia():
        return "nvidia"
    if _has_vulkan():
        return "vulkan"
    return "cpu"


def asset_suffix_for_hardware(hardware: str) -> str:
    """The release-asset suffix to download for a hardware class."""
    if hardware in ("nvidia", "vulkan"):
        return ASSET_VULKAN
    if hardware == "cpu":
        return ASSET_CPU
    raise AudiocppError(f"Unknown hardware class {hardware!r}; expected 'nvidia', 'vulkan' or 'cpu'.")


# --------------------------------------------------------------------------- #
# Locking
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """An exclusive advisory lock on ``path``, held for the ``with`` block.

    Used so two processes importing the pack at the same time cannot both
    download and unpack the bundle. ``fcntl`` is POSIX-only, which is fine: the
    pack supports Linux only.
    """
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# --------------------------------------------------------------------------- #
# Binary provisioning
# --------------------------------------------------------------------------- #


def latest_release() -> tuple[str, dict[str, str]]:
    """The latest release's tag and its assets, as ``{name: download_url}``.

    Raises:
        AudiocppError: If the release cannot be fetched or parsed.
    """
    request = urllib.request.Request(
        RELEASES_API,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "tts-node-pack"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except Exception as exc:  # noqa: BLE001 - re-raised with the URL for context
        raise AudiocppError(f"Could not query the latest audio.cpp release at {RELEASES_API}: {exc}") from exc

    tag = payload.get("tag_name")
    if not tag:
        raise AudiocppError(f"The release at {RELEASES_API} has no tag_name.")
    assets = {asset["name"]: asset["browser_download_url"] for asset in payload.get("assets", [])}
    return tag, assets


def _download(url: str, destination: Path) -> None:
    """Stream ``url`` into ``destination``.

    Raises:
        AudiocppError: Naming both the URL and the destination, so a failed
            download is diagnosable from the message alone.
    """
    try:
        with urllib.request.urlopen(url, timeout=300) as response, open(destination, "wb") as handle:
            shutil.copyfileobj(response, handle)
    except Exception as exc:  # noqa: BLE001 - re-raised with the URL for context
        raise AudiocppError(f"Failed to download the audiocpp_cli bundle from {url} to {destination}: {exc}") from exc


def _unpack(archive: Path, destination: Path) -> None:
    """Extract a ``.tar.gz`` bundle into ``destination``."""
    import tarfile

    try:
        with tarfile.open(archive) as handle:
            handle.extractall(destination, filter="data")
    except Exception as exc:  # noqa: BLE001 - re-raised with the paths for context
        raise AudiocppError(f"Failed to unpack the audiocpp_cli bundle {archive} into {destination}: {exc}") from exc


def provision_binary(force: bool = False) -> Path:
    """Ensure the ``audiocpp_cli`` bundle is present, downloading it if needed.

    Args:
        force: Re-download even when the CLI is already present.

    Returns:
        The path to the CLI executable.

    Raises:
        AudiocppError: If the release cannot be queried, the expected asset is
            absent, the download fails, or the bundle does not contain the CLI.
    """
    if CLI_PATH.exists() and not force:
        return CLI_PATH

    with file_lock(LOCK_PATH):
        # Another process may have provisioned while we waited for the lock.
        if CLI_PATH.exists() and not force:
            return CLI_PATH

        tag, assets = latest_release()
        suffix = asset_suffix_for_hardware(detect_hardware())
        name = f"audio-{tag}-{suffix}.tar.gz"
        url = assets.get(name)
        if url is None:
            raise AudiocppError(
                f"Release {tag} has no asset named {name}. "
                f"Available assets: {', '.join(sorted(assets)) or '(none)'}."
            )

        BIN_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as staging:
            archive = Path(staging) / name
            _download(url, archive)
            _unpack(archive, BIN_DIR)

        if not CLI_PATH.exists():
            raise AudiocppError(
                f"The audiocpp_cli bundle from {url} was unpacked into {BIN_DIR} "
                f"but {CLI_PATH} is missing."
            )
        CLI_PATH.chmod(0o755)
        logger.info("Provisioned audiocpp_cli %s into %s.", tag, BIN_DIR)
        return CLI_PATH


def ensure_binary() -> Path:
    """The CLI path, provisioning it first if necessary.

    This is the call the node makes at run time, so a failure raises.
    """
    if CLI_PATH.exists():
        return CLI_PATH
    return provision_binary()


def provision_at_import() -> None:
    """Attempt provisioning at pack import, without ever raising.

    InvokeAI imports the pack during startup, so a slow or failed download must
    not block or break the launch. A failure is logged as a clear warning and
    the error is raised later, when a node actually runs (via
    :func:`ensure_binary`).
    """
    try:
        provision_binary()
    except Exception as exc:  # noqa: BLE001 - deliberately non-fatal at import
        logger.warning(
            "audiocpp_cli is not available yet (%s). It will be downloaded on first use; "
            "check network access and free space in %s if the node then fails.",
            exc,
            BIN_DIR,
        )


# --------------------------------------------------------------------------- #
# Model provisioning
# --------------------------------------------------------------------------- #


def model_spec_path() -> Path:
    """The family's spec file inside the downloaded bundle."""
    return BIN_DIR / "model_specs" / f"{FAMILY}.json"


def family_packages(spec_path: Path | None = None) -> list[dict[str, Any]]:
    """The family's model packages, as declared in its spec.

    Raises:
        AudiocppError: If the spec is missing or malformed.
    """
    path = spec_path or model_spec_path()
    try:
        payload = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise AudiocppError(
            f"The model spec {path} is missing. The audiocpp_cli bundle must be provisioned first."
        ) from exc
    except (OSError, ValueError) as exc:
        raise AudiocppError(f"Could not read the model spec {path}: {exc}") from exc
    return list(payload.get("packages", []))


def variant_of_package(package_id: str) -> str:
    """The variant a package id belongs to.

    Raises:
        AudiocppError: If the id names no known variant.
    """
    if VARIANT_CUSTOM_VOICE in package_id:
        return VARIANT_CUSTOM_VOICE
    if VARIANT_VOICE_DESIGN in package_id:
        return VARIANT_VOICE_DESIGN
    if VARIANT_BASE in package_id:
        return VARIANT_BASE
    raise AudiocppError(f"Cannot tell the variant of package {package_id!r}.")


def model_path_for_package(package_id: str, spec_path: Path | None = None) -> Path:
    """Where a package's weights live once installed under :data:`MODELS_DIR`.

    A GGUF package declares a single ``.gguf`` file; a safetensors package
    declares a directory of files, in which case the directory is returned.

    Raises:
        AudiocppError: If the package is unknown or declares no files.
    """
    for package in family_packages(spec_path):
        if package.get("id") != package_id:
            continue
        files = package.get("files") or []
        if not files:
            raise AudiocppError(f"Package {package_id!r} declares no files.")
        if package.get("format") == "gguf":
            return MODELS_DIR / files[0]
        return MODELS_DIR / package["target_directory"]
    raise AudiocppError(f"Unknown package {package_id!r} for family {FAMILY!r}.")


def ensure_model(package_id: str, spec_path: Path | None = None) -> Path:
    """Ensure a package's weights are installed, downloading them if needed.

    Returns:
        The path to the weights (a ``.gguf`` file, or a directory).

    Raises:
        AudiocppError: If the download fails or the weights are still missing.
    """
    ensure_binary()
    target = model_path_for_package(package_id, spec_path)
    if target.exists():
        return target

    if not MODEL_MANAGER.exists():
        raise AudiocppError(
            f"The model downloader {MODEL_MANAGER} is missing from the audiocpp_cli bundle."
        )

    command = [
        "python3",
        str(MODEL_MANAGER),
        "install",
        package_id,
        "--models-root",
        str(MODELS_DIR),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3600, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AudiocppError(f"Could not run the model downloader {MODEL_MANAGER}: {exc}") from exc

    if result.returncode != 0:
        raise AudiocppError(
            f"Downloading model package {package_id!r} into {MODELS_DIR} failed "
            f"(exit {result.returncode}): {result.stderr.strip() or result.stdout.strip()}"
        )
    if not target.exists():
        raise AudiocppError(
            f"Model package {package_id!r} was installed into {MODELS_DIR} but {target} is missing."
        )
    return target


# --------------------------------------------------------------------------- #
# Argument building
# --------------------------------------------------------------------------- #


def task_for_variant(variant: str) -> str:
    """The CLI ``--task`` for a variant.

    VoiceDesign uses ``vdes``; CustomVoice and Base both use ``tts``.
    """
    if variant == VARIANT_VOICE_DESIGN:
        return "vdes"
    if variant in (VARIANT_CUSTOM_VOICE, VARIANT_BASE):
        return "tts"
    raise AudiocppError(f"Unknown variant {variant!r}.")


def build_args(
    *,
    model_path: Path,
    backend: str,
    text: str,
    out_path: Path,
    variant: str,
    speaker: str | None = None,
    instruct: str | None = None,
    language: str | None = None,
    voice_ref: Path | None = None,
    reference_text: str | None = None,
    x_vector_only_mode: bool = False,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
    do_sample: bool | None = None,
    seed: int | None = None,
) -> list[str]:
    """Build the ``audiocpp_cli`` argument list for one synthesis.

    Only the arguments that apply to the selected variant are emitted, so a
    CustomVoice package never receives ``--voice-ref`` and a VoiceDesign package
    never receives ``--speaker``.

    Args:
        seed: The node's seed, where ``0`` means "a fresh random seed each run".
            The CLI spells that ``-1``.

    Raises:
        AudiocppError: If ``backend`` is unknown, or a variant is missing an
            input it requires.
    """
    try:
        backend_args = BACKEND_ARGS[backend]
    except KeyError:
        raise AudiocppError(
            f"Unknown backend {backend!r}; expected one of: {', '.join(sorted(BACKEND_ARGS))}."
        ) from None

    args = [
        str(CLI_PATH),
        "--task",
        task_for_variant(variant),
        "--family",
        FAMILY,
        "--model",
        str(model_path),
        *backend_args,
        "--text",
        text,
        "--out",
        str(out_path),
    ]

    if variant == VARIANT_CUSTOM_VOICE:
        if not speaker:
            raise AudiocppError("A CustomVoice model needs a speaker.")
        args += ["--speaker", speaker]
    elif variant == VARIANT_BASE:
        if voice_ref is None:
            raise AudiocppError("A Base model needs a reference WAV (voice_ref).")
        args += ["--voice-ref", str(voice_ref)]
        if reference_text:
            args += ["--reference-text", reference_text]
        elif x_vector_only_mode:
            args += ["--request-option", "x_vector_only_mode=true"]

    # `instruct` is the style instruction for CustomVoice and the voice
    # description for VoiceDesign; Base ignores it.
    if variant in (VARIANT_CUSTOM_VOICE, VARIANT_VOICE_DESIGN) and instruct:
        args += ["--instruct", instruct]

    if language:
        args += ["--language", language]
    if max_tokens is not None:
        args += ["--max-tokens", str(max_tokens)]
    if temperature is not None:
        args += ["--temperature", str(temperature)]
    if top_p is not None:
        args += ["--top-p", str(top_p)]
    if top_k is not None:
        args += ["--top-k", str(top_k)]
    if repetition_penalty is not None:
        args += ["--repetition-penalty", str(repetition_penalty)]
    if do_sample is not None:
        args += ["--request-option", f"do_sample={'true' if do_sample else 'false'}"]
    if seed is not None:
        args += ["--seed", str(-1 if seed == 0 else seed)]

    return args


# --------------------------------------------------------------------------- #
# Running and reading the WAV back
# --------------------------------------------------------------------------- #


def clear_wav_dir() -> None:
    """Empty :data:`WAV_DIR`, so a stale WAV can never be read back as output."""
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    for entry in WAV_DIR.iterdir():
        if entry.is_file() or entry.is_symlink():
            entry.unlink()
        elif entry.is_dir():
            shutil.rmtree(entry)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV into a ``(channels, samples)`` float32 array in [-1, 1].

    Uses the stdlib ``wave`` module rather than ``soundfile``, which is not in
    InvokeAI's venv. The CLI writes 16-bit PCM.

    Returns:
        The waveform and its sample rate.

    Raises:
        AudiocppError: If the file is missing, not a WAV, or uses an unsupported
            sample width.
    """
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except FileNotFoundError as exc:
        raise AudiocppError(f"The CLI reported success but {path} does not exist.") from exc
    except (wave.Error, OSError) as exc:
        raise AudiocppError(f"Could not read the WAV at {path}: {exc}") from exc

    if sample_width == 1:
        # 8-bit WAV is unsigned.
        samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        samples = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise AudiocppError(f"Unsupported WAV sample width {sample_width} bytes in {path}.")

    if channels > 1:
        samples = samples.reshape(-1, channels).T
    else:
        samples = samples[np.newaxis, :]
    return np.ascontiguousarray(samples, dtype=np.float32), sample_rate


def run_cli(args: list[str], timeout: float = 3600) -> subprocess.CompletedProcess[str]:
    """Run ``audiocpp_cli`` and return the completed process.

    Raises:
        AudiocppError: If the CLI cannot be started or exits non-zero, with its
            stderr included in the message.
    """
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AudiocppError(f"Could not run {args[0]}: {exc}") from exc
    if result.returncode != 0:
        raise AudiocppError(
            f"audiocpp_cli failed (exit {result.returncode}): "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    return result


def synthesize(
    *,
    package_id: str,
    backend: str,
    text: str,
    speaker: str | None = None,
    instruct: str | None = None,
    language: str | None = None,
    voice_ref: Path | None = None,
    reference_text: str | None = None,
    x_vector_only_mode: bool = False,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
    do_sample: bool | None = None,
    seed: int | None = None,
    timeout: float = 3600,
) -> tuple[np.ndarray, int]:
    """Provision what is needed, synthesize, and read the WAV back.

    Returns:
        The ``(channels, samples)`` float32 waveform and its sample rate.
    """
    model_path = ensure_model(package_id)
    variant = variant_of_package(package_id)

    clear_wav_dir()
    args = build_args(
        model_path=model_path,
        backend=backend,
        text=text,
        out_path=WAV_PATH,
        variant=variant,
        speaker=speaker,
        instruct=instruct,
        language=language,
        voice_ref=voice_ref,
        reference_text=reference_text,
        x_vector_only_mode=x_vector_only_mode,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        seed=seed,
    )
    run_cli(args, timeout=timeout)
    return read_wav(WAV_PATH)
