"""Download the DiffusionPen HF release into the repo layout the README expects.

Puts the model release under experiments/DiffusionPen/ (saved_iam_data,
style_models, diffusionpen_iam_model_path) and lets the SD1.5/CANINE
components land in the shared HF cache used by the rest of the blog.
"""
import os
import time

HF_HOME = "/home/tarun/article/experiments/hf_cache"
os.environ["HF_HOME"] = HF_HOME

from huggingface_hub import hf_hub_download  # noqa: E402

REPO = "konnik/DiffusionPen"
LOCAL = "/home/tarun/article/experiments/DiffusionPen"

FILES = [
    "diffusionpen_iam_model_path/models/ema_ckpt.pt",
    "saved_iam_data/train_word_IAM.pt",
    "style_models/iam_style_diffusionpen.pth",
]

t0 = time.time()
for f in FILES:
    t1 = time.time()
    p = hf_hub_download(
        repo_id=REPO,
        filename=f,
        local_dir=LOCAL,
        local_dir_use_symlinks=False,
    )
    print(f"downloaded {f} ({time.time()-t1:.0f}s) -> {p}", flush=True)

print(f"all DiffusionPen files done in {time.time()-t0:.0f}s", flush=True)
