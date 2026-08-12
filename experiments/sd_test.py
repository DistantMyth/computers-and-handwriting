"""Text-to-image (SD-Turbo) test: can a generic image generator write?

Prompts request handwritten notes; we time generation and save images.
Runs on CPU with fp16 weights (this machine: i5-13450HX, 16 threads, 15GB RAM).
"""
import time
import os

OUT = "/home/tarun/article/experiments/out"
os.environ.setdefault("HF_HOME", "/home/tarun/article/experiments/hf_cache")

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

t0 = time.time()
pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float16,
    variant="fp16",
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cpu")
print(f"model load: {time.time()-t0:.1f}s")

PROMPT = (
    "a photo of a handwritten note on lined notebook paper, "
    "written in blue ballpoint pen, the text reads "
    "'the quick brown fox jumps over the lazy dog', close up, realistic"
)

for seed in [1, 42, 7]:
    t0 = time.time()
    gen = torch.Generator().manual_seed(seed)
    img = pipe(
        PROMPT,
        num_inference_steps=4,
        guidance_scale=0.0,
        generator=gen,
        height=512,
        width=768,
    ).images[0]
    dt = time.time() - t0
    img.save(f"{OUT}/sd_turbo_seed{seed}.png")
    print(f"seed {seed}: {dt:.1f}s")
