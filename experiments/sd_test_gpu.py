"""Text-to-image (SD-Turbo) test on GPU (RTX 4050 6GB)."""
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
pipe = pipe.to("cuda")
print(f"model load (download cached): {time.time()-t0:.1f}s")

PROMPT = (
    "a photo of a handwritten note on lined notebook paper, "
    "written in blue ballpoint pen, the text reads "
    "'the quick brown fox jumps over the lazy dog', close up, realistic"
)

times = []
for seed in [1, 42, 7]:
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    img = pipe(
        PROMPT,
        num_inference_steps=4,
        guidance_scale=0.0,
        generator=gen,
        height=512,
        width=768,
    ).images[0]
    dt = time.time() - t0
    times.append(dt)
    img.save(f"{OUT}/sd_turbo_seed{seed}.png")
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"seed {seed}: {dt:.2f}s, peak VRAM {peak:.2f}GB")

print(f"avg: {sum(times)/len(times):.2f}s per image")
