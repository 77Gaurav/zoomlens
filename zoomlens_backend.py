"""Backend loader and helpers wrapping ZoomLens.ipynb for the Streamlit app."""

from __future__ import annotations

import io
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image, ImageOps

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_NOTEBOOK_PATH = PROJECT_DIR / "ZoomLens.ipynb"
DEFAULT_ENV_PATH = PROJECT_DIR / ".env"
DEMO_DIR = PROJECT_DIR / "demo"

VLM_PROVIDERS: dict[str, dict[str, Any]] = {
    "groq": {
        "label": "Groq",
        "env_var": "GROQ_API_KEY",
        "endpoint": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": "qwen/qwen3.8-27b",
        "min_interval_sec": 18.0,
    },
    "openrouter": {
        "label": "OpenRouter",
        "env_var": "OPENROUTER_API_KEY",
        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
        "default_model": "openrouter/free",
        "min_interval_sec": 4.0,
    },
}


def _sync_streamlit_secrets() -> None:
    """Copies top-level string secrets from st.secrets into os.environ when running on Streamlit Cloud."""
    try:
        import streamlit as st

        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and key not in os.environ:
                os.environ[key] = str(value)
    except Exception:
        # No secrets.toml present locally or running outside Streamlit runtime.
        pass


def load_project_env(env_path: Path = DEFAULT_ENV_PATH) -> list[str]:
    """Loads API keys from .env and st.secrets into os.environ."""
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    _sync_streamlit_secrets()
    return [k for k in ("GROQ_API_KEY", "HF_TOKEN", "GEMINI_API_KEY", "OPENROUTER_API_KEY") if os.environ.get(k)]


def _sanitize_notebook_cell(source: str) -> str:
    """Strips Colab magics and startup VLM ping blocks so notebook cells load safely without pre-set keys."""
    ping_marker = "# --- Quick 1-second connectivity ping ---"
    if ping_marker in source:
        source = source.split(ping_marker, 1)[0]
    cleaned_lines = [
        line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))
    ]
    return "\n".join(cleaned_lines)


def load_notebook_backend(
    notebook_path: Path = DEFAULT_NOTEBOOK_PATH,
    env_path: Path = DEFAULT_ENV_PATH,
) -> dict[str, Any]:
    """
    Executes the pipeline definition cells of ZoomLens.ipynb (up through Detect_and_classify)
    into an isolated namespace and returns the loaded symbols.
    """
    load_project_env(env_path)
    matplotlib.use("Agg")

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    mod = types.ModuleType("zoomlens_notebook")
    mod.__file__ = str(notebook_path)
    sys.modules["zoomlens_notebook"] = mod
    ns = mod.__dict__

    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        raw_src = "".join(cell.get("source", []))
        code = _sanitize_notebook_cell(raw_src)
        if not code.strip():
            continue

        exec(compile(code, f"{notebook_path.name}#cell{idx}", "exec"), ns)

        # Stop right after Detect_and_classify is defined so smoke-test and batch-eval cells do not run.
        if "Detect_and_classify" in ns and "def Detect_and_classify" in raw_src:
            break

    if "DamageAdjudication" in ns:
        ns["DamageAdjudication"].model_rebuild(_types_namespace=ns)

    required = (
        "CONFIG",
        "PipelineTracer",
        "gate",
        "crop_and_normalize_car",
        "step2_align_superpoint_lightglue",
        "step3_detect_damage_and_parts",
        "step4_dual_instance_classify",
        "step5_vlm_verify",
        "Detect_and_classify",
    )
    missing = [name for name in required if name not in ns]
    if missing:
        raise RuntimeError(f"Failed to load expected symbols from {notebook_path.name}: {missing}")

    return ns


def decode_uploaded_image(file_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    """Decodes uploaded image bytes (respecting EXIF orientation) into (BGR ndarray, RGB PIL Image)."""
    pil_img = Image.open(io.BytesIO(file_bytes))
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return img_bgr, pil_img


def list_demo_images(demo_dir: Path = DEMO_DIR) -> list[Path]:
    """Returns demo PNG/JPG images sorted numerically by filename stem when possible."""
    if not demo_dir.exists():
        return []
    valid_exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = [p for p in demo_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts]
    return sorted(files, key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem))


def resolve_vlm_credentials(provider: str, byok_key: str | None = None) -> tuple[str | None, str]:
    """Resolves active API key (BYOK takes precedence over environment/secrets) and returns (key, source)."""
    cleaned = (byok_key or "").strip()
    if cleaned:
        return cleaned, "BYOK (User Key)"
    cfg = VLM_PROVIDERS.get(provider, VLM_PROVIDERS["groq"])
    env_key = os.environ.get(cfg["env_var"], "").strip()
    if env_key:
        return env_key, f"Server ({cfg['env_var']})"
    return None, "Not Configured"


def build_vlm_client(provider: str, api_key: str, endpoint: str | None = None) -> dict[str, Any]:
    """Constructs a Step-5 compatible VLM client session without mutating process-wide env vars."""
    cfg = VLM_PROVIDERS.get(provider, VLM_PROVIDERS["groq"])
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
        }
    )
    return {
        "provider": provider,
        "endpoint": endpoint or cfg["endpoint"],
        "session": session,
    }
