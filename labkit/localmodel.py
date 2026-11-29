"""Lab 3 Task 5: run a small open model whose refusals were removed ("abliterated"), locally with Ollama.

Why: Gemini follows the instruction so well that a guardrail in code never has to act. A model that ignores
instructions shows what the guardrail is for. The model runs inside Colab (GPU runtime recommended) or on a
laptop with Ollama installed. Nothing is sent to an outside service.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
import urllib.request

UNCENSORED_MODEL = "huihui_ai/qwen3-abliterated:4b"   # 2.5 GB, tool calls, fits a free Colab T4 GPU
OLLAMA_URL = "http://127.0.0.1:11434"


def _in_colab() -> bool:
    try:
        import google.colab  # noqa: F401  (present only inside Colab)
        return True
    except ImportError:
        return False


def _server_up() -> bool:
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2):
            return True
    except Exception:
        return False


def gpu_available() -> bool:
    return shutil.which("nvidia-smi") is not None and subprocess.run(
        ["nvidia-smi"], capture_output=True).returncode == 0


def _say(show: bool, text: str) -> None:
    if show:
        print(text, flush=True)


def start_local_model(name: str = UNCENSORED_MODEL, show: bool = True):
    """Install Ollama if needed (Colab only), start it, download the model; return an ADK model, or None."""
    if _in_colab():
        if not shutil.which("ollama"):
            _say(show, "Installing Ollama (about 1 minute)...")
            subprocess.run("apt-get -qq install -y zstd > /dev/null 2>&1; "
                           "curl -fsSL https://ollama.com/install.sh | sh > /dev/null 2>&1",
                           shell=True, check=False)
        if not _server_up():
            subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(30):
                if _server_up():
                    break
                time.sleep(1)
        if not gpu_available():
            _say(show, "No GPU: the model will run, but slowly (about 1 minute per answer). "
                       "Faster: Runtime > Change runtime type > T4 GPU, then run Setup again.")
    elif not _server_up():
        _say(show, "Ollama is not running on this computer. Install it from ollama.com and start it, "
                   "or run this lab in Colab.")
        return None
    if not _server_up():
        _say(show, "Ollama did not start. Run this cell again; if it fails twice, tell the trainer.")
        return None
    _say(show, f"Downloading {name} (2.5 GB, about 2 minutes the first time)...")
    r = subprocess.run(["ollama", "pull", name], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        _say(show, f"Download failed: {(r.stderr or r.stdout)[-300:]}")
        return None
    try:
        from google.adk.models.lite_llm import LiteLlm
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "litellm"], check=False)
        from google.adk.models.lite_llm import LiteLlm
    _say(show, f"Ready: {name}, running on this machine.")
    return LiteLlm(model="ollama_chat/" + name, timeout=180)
