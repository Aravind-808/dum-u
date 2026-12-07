# import os
# import urllib.request
# from huggingface_hub import hf_hub_download

# os.makedirs("models/vad", exist_ok=True)
# os.makedirs("models/moonshine", exist_ok=True)

# vad_path = "models/vad/silero_vad.onnx"
# if not os.path.exists(vad_path):
#     print("Downloading Silero VAD ONNX...")
#     urllib.request.urlretrieve(
#         "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
#         vad_path,
#     )

# print("Downloading Moonshine Tiny (int8 ONNX)...")
# repo = "onnx-community/moonshine-tiny-ONNX"
# files = [
#     "config.json",
#     "tokenizer.json",
#     "onnx/encoder_model.onnx",
#     "onnx/decoder_model_merged_int8.onnx",
# ]
# for f in files:
#     hf_hub_download(repo_id=repo, filename=f, local_dir="models/moonshine")

# print("Done! All models ready in ./models/")

# update_stt_base.py
import os
from huggingface_hub import hf_hub_download

os.makedirs("models/moonshine_base", exist_ok=True)
repo = "onnx-community/moonshine-base-ONNX"
for f in [
    "config.json",
    "tokenizer.json",
    "onnx/encoder_model.onnx",
    "onnx/decoder_model_merged_int8.onnx",
]:
    hf_hub_download(repo_id=repo, filename=f, local_dir="models/moonshine_base")
print("Moonshine Base ready!")