"""
serve_modal.py: serve the fine-tuned Ledger AI model with vLLM on Modal.

OpenAI-compatible endpoint, API-key protected, scales to zero when idle.

One-time setup (PowerShell, from this folder):
  python -m pip install modal
  python -m modal setup
  python -m modal secret create huggingface HF_TOKEN=hf_your_NEW_token
  python -m modal secret create ledger-api LEDGER_KEY=<long random password>

Deploy:
  python -m modal deploy serve_modal.py

Then point the app at it:
  $env:MODEL_URL = "https://<workspace>--ledger-ai-serve.modal.run/v1"
  $env:MODEL_KEY = "<the same LEDGER_KEY>"
  npm start

The first request after idle has a cold start (about 1 to 3 minutes). Warm requests are fast.
"""
import os
import subprocess

import modal

MODEL = "abdoulsalamally/ledger-ai-3b"   # merged 16-bit model you pushed from Colab
GPU = "L4"                               # 24 GB, plenty for a 3B model in 16-bit
VLLM_VERSION = "0.34.0"                  # the version that passed your benchmark on Colab
IDLE_SECONDS = 300                       # stay warm 5 minutes after the last request, then scale to zero

# True  = faster cold start (skips CUDA-graph capture), slightly slower per request.
# False = best per-request speed. Use False if you re-measure latency for the README.
FAST_BOOT = True

image = modal.Image.debian_slim(python_version="3.12").pip_install(f"vllm=={VLLM_VERSION}")

# Cache model weights and vLLM's compile cache between cold starts.
hf_cache = modal.Volume.from_name("ledger-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("ledger-vllm-cache", create_if_missing=True)

app = modal.App("ledger-ai")


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_name("ledger-api")],
    scaledown_window=IDLE_SECONDS,
    timeout=60 * 20,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=60 * 10)
def serve():
    cmd = [
        "vllm", "serve", MODEL,
        "--served-model-name", "ledger",     # the name eval.py and the app use
        "--host", "0.0.0.0", "--port", "8000",
        "--dtype", "half",                   # same setting that worked in your Colab benchmark
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.90",
        "--api-key", os.environ["LEDGER_KEY"],
    ]
    if FAST_BOOT:
        cmd.append("--enforce-eager")
    subprocess.Popen(cmd)