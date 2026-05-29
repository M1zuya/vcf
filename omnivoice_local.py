"""Local OmniVoice model path resolution and HuggingFace Hub setup."""
from __future__ import annotations

import glob
import os
from typing import Iterable, Optional

DEFAULT_HF_REPO = "k2-fsa/OmniVoice"
DEFAULT_AUDIO_TOKENIZER_REPO = "eustlb/higgs-audio-v2-tokenizer"

_VCF_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOCAL_MODEL_DIR = os.path.join(_VCF_ROOT, "models", "k2-fsa-OmniVoice")
DEFAULT_LOCAL_AUDIO_TOKENIZER_DIR = os.path.join(
    _VCF_ROOT, "models", "eustlb-higgs-audio-v2-tokenizer"
)

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "GIT_HTTP_PROXY",
    "GIT_HTTPS_PROXY",
    "SOCKS_PROXY",
    "SOCKS5_PROXY",
    "socks_proxy",
    "socks5_proxy",
)


def configure_hf_hub() -> None:
    """Apply Hub defaults for restricted networks (mirror, optional proxy bypass)."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    if os.environ.get("OMNIVOICE_CLEAR_PROXY", "1").lower() in ("1", "true", "yes"):
        for key in _PROXY_ENV_KEYS:
            os.environ.pop(key, None)


def _is_valid_omnivoice_dir(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    return os.path.isfile(os.path.join(path, "config.json")) and (
        os.path.isfile(os.path.join(path, "model.safetensors"))
        or os.path.isfile(os.path.join(path, "pytorch_model.bin"))
    )


def _is_valid_audio_tokenizer_dir(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    return os.path.isfile(os.path.join(path, "config.json"))


def _hf_cache_snapshot(repo_id: str) -> Optional[str]:
    cache_root = os.path.join(
        os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface")),
        "hub",
    )
    repo_folder = "models--" + repo_id.replace("/", "--")
    pattern = os.path.join(cache_root, repo_folder, "snapshots", "*")
    snapshots = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    for snapshot in snapshots:
        if _is_valid_omnivoice_dir(snapshot) or _is_valid_audio_tokenizer_dir(snapshot):
            return snapshot
    return None


def _candidate_local_dirs(repo_id: str) -> Iterable[str]:
    if repo_id == DEFAULT_HF_REPO:
        yield from (
            os.environ.get("OMNIVOICE_MODEL_PATH", ""),
            DEFAULT_LOCAL_MODEL_DIR,
        )
    elif repo_id == DEFAULT_AUDIO_TOKENIZER_REPO:
        yield from (
            os.environ.get("OMNIVOICE_AUDIO_TOKENIZER_PATH", ""),
            DEFAULT_LOCAL_AUDIO_TOKENIZER_DIR,
        )

    cached = _hf_cache_snapshot(repo_id)
    if cached:
        yield cached


def resolve_model_path(name_or_path: str) -> str:
    """
    Resolve a HuggingFace repo id or path to a local directory.

    Order: explicit local dir -> env/local defaults -> HF cache -> download.
    """
    if os.path.isdir(name_or_path):
        if name_or_path.endswith("audio_tokenizer") and _is_valid_audio_tokenizer_dir(
            name_or_path
        ):
            return name_or_path
        if _is_valid_omnivoice_dir(name_or_path):
            return name_or_path
        if _is_valid_audio_tokenizer_dir(name_or_path):
            return name_or_path
        if os.path.isfile(os.path.join(name_or_path, "config.json")):
            return name_or_path

    for candidate in _candidate_local_dirs(name_or_path):
        if candidate and os.path.isdir(candidate):
            if name_or_path == DEFAULT_HF_REPO and _is_valid_omnivoice_dir(candidate):
                return candidate
            if name_or_path == DEFAULT_AUDIO_TOKENIZER_REPO and _is_valid_audio_tokenizer_dir(
                candidate
            ):
                return candidate

    configure_hf_hub()
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(name_or_path, local_files_only=True)
    except Exception:
        pass

    allow_download = os.environ.get("OMNIVOICE_ALLOW_DOWNLOAD", "0").lower() in (
        "1",
        "true",
        "yes",
    )
    exc: BaseException = FileNotFoundError(
        f"本地未找到模型 '{name_or_path}'，且未开启联网下载。"
    )
    if allow_download:
        try:
            return snapshot_download(name_or_path)
        except Exception as download_exc:
            exc = download_exc

    hint = (
        f"\n无法加载模型 '{name_or_path}'。\n"
        f"请在本机或其它有网络的机器上下载后拷贝到:\n"
        f"  {DEFAULT_LOCAL_MODEL_DIR}\n"
        f"下载示例（有网络时）:\n"
        f"  bash {os.path.join(_VCF_ROOT, 'download_omnivoice_models.sh')}\n"
        f"或:\n"
        f"  export HF_ENDPOINT=https://hf-mirror.com\n"
        f"  export OMNIVOICE_ALLOW_DOWNLOAD=1\n"
        f"  hf download {name_or_path} --local-dir {DEFAULT_LOCAL_MODEL_DIR}\n"
        f"或通过环境变量指定已有目录:\n"
        f"  export OMNIVOICE_MODEL_PATH=/path/to/k2-fsa-OmniVoice\n"
    )
    raise RuntimeError(f"{exc}{hint}") from exc


def default_model_path() -> str:
    """Preferred model path: local dir if present, else HF repo id."""
    for candidate in _candidate_local_dirs(DEFAULT_HF_REPO):
        if candidate and _is_valid_omnivoice_dir(candidate):
            return candidate
    return os.environ.get("OMNIVOICE_MODEL_PATH", DEFAULT_HF_REPO)


def load_reference_text(
    ref_audio_path: str, env_key: str = "OMNIVOICE_REF_TEXT"
) -> Optional[str]:
    """Load reference transcript from env or a .txt file beside the audio."""
    text = os.environ.get(env_key, "").strip()
    if text:
        return text
    txt_path = os.path.splitext(ref_audio_path)[0] + ".txt"
    if os.path.isfile(txt_path):
        with open(txt_path, encoding="utf-8") as f:
            return f.read().strip()
    return None


def is_omnivoice_model_ready(path: Optional[str] = None) -> bool:
    """Return True if the given path (or default) contains a loadable OmniVoice checkpoint."""
    path = path or default_model_path()
    if _is_valid_omnivoice_dir(path):
        return True
    return path != DEFAULT_HF_REPO and os.path.isfile(os.path.join(path, "config.json"))
