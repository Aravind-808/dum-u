import json
import re
import subprocess
import sys
import urllib.request

py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"

driver_cuda = 0
try:
    smi = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.DEVNULL)
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi)
    if m:
        driver_cuda = int(m.group(1)) * 10 + int(m.group(2))
except Exception:
    pass

req = urllib.request.Request(
    "https://api.github.com/repos/JamePeng/llama-cpp-python/releases?per_page=40",
    headers={"User-Agent": "python-urllib"},
)
with urllib.request.urlopen(req, timeout=15) as resp:
    releases = json.loads(resp.read().decode("utf-8"))

matches = []
for rel in releases:
    tag = rel.get("tag_name", "")
    for asset in rel.get("assets", []):
        name = asset["name"]
        if not name.endswith(".whl") or "win_amd64" not in name:
            continue
        if py_tag not in name and "py3-none" not in name:
            continue

        cu_m = re.search(r"cu(\d+)", tag + name)
        cu_ver = int(cu_m.group(1)) if cu_m else 0
        if cu_ver and driver_cuda and cu_ver > driver_cuda:
            continue

        is_cuda = 1 if (cu_ver > 0 and driver_cuda > 0) else 0
        ver_m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", tag)
        ver_tuple = tuple(map(int, ver_m.groups())) if ver_m else (0, 0, 0)
        is_all_variants = 1 if ver_tuple >= (0, 3, 39) else 0
        is_safe_old = 1 if ("basic" in (tag + name).lower() or "avx2" in (tag + name).lower()) else 0

        if is_all_variants or is_safe_old or is_cuda == 0:
            matches.append(((is_cuda, is_all_variants, ver_tuple, cu_ver), name, asset["browser_download_url"]))

matches.sort(reverse=True)
if not matches:
    raise RuntimeError(f"No compatible win_amd64 wheel found for {py_tag} (driver CUDA {driver_cuda})")

print("Top matches:")
for _, name, _ in matches[:5]:
    print(" -", name)

_, chosen_name, chosen_url = matches[0]
print("\nInstalling:", chosen_url)

subprocess.call([sys.executable, "-m", "pip", "uninstall", "llama-cpp-python", "-y"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", chosen_url])