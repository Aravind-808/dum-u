# setup_llm.py
import os
from huggingface_hub import hf_hub_download

os.makedirs("models/llm", exist_ok=True)
print("Downloading Qwen3-0.6B (Q4_K_M GGUF, ~400 MB)...")
path = hf_hub_download(
    repo_id="unsloth/Qwen3-0.6B-GGUF",
    filename="Qwen3-0.6B-Q4_K_M.gguf",
    local_dir="models/llm",
)
print("Saved to:", path)