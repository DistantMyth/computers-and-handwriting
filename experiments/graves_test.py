"""Graves RNN (MDN-LSTM) handwriting generation tests.

Runs the sjvasquez/handwriting-synthesis checkpoint (Graves 2013 model
retrained by Sean Vasquez) and captures:
  - generation timing (model load vs generation)
  - style variants (styles 0..12 from pretrained style vectors)
  - bias (sampling temperature) variants
  - determinism: same input, two runs
"""
import os
import sys
import time
import json

SRC_DIR = "/tmp/HandWrite/backend/app/models_src/handwriting-synthesis-master"
CHECKPOINT_DIR = "/home/tarun/article/experiments/graves-checkpoints"
OUT_DIR = "/home/tarun/article/experiments/out"

os.chdir(SRC_DIR)
sys.path.insert(0, SRC_DIR)

import numpy as np
from demo import Hand

SAMPLE = [
    "The quick brown fox jumps over the lazy dog and runs to the river.",
    "Handwriting is a continuous stream of strokes, not discrete letters,",
    "which makes it hard for computers to read and to write by hand.",
]

results = {}

t0 = time.time()
hand = Hand(checkpoint_dir=CHECKPOINT_DIR)
t_load = time.time() - t0
results["model_load_seconds"] = round(t_load, 2)
print(f"Model load: {t_load:.2f}s")

# --- Test 1: default generation (style 9, bias 0.75), timed ---
t0 = time.time()
hand.write(
    filename=os.path.join(OUT_DIR, "graves_default.svg"),
    lines=SAMPLE, biases=[0.75]*3, styles=[9]*3,
)
t_gen = time.time() - t0
results["gen_3lines_seconds"] = round(t_gen, 2)
n_chars = sum(len(l) for l in SAMPLE)
results["chars"] = n_chars
results["chars_per_sec"] = round(n_chars / t_gen, 1)
print(f"Generated {n_chars} chars in {t_gen:.2f}s = {n_chars/t_gen:.1f} chars/s")

# --- Test 2: determinism (same input twice) ---
hand.write(filename=os.path.join(OUT_DIR, "graves_runA.svg"), lines=SAMPLE, biases=[0.75]*3, styles=[9]*3)
hand.write(filename=os.path.join(OUT_DIR, "graves_runB.svg"), lines=SAMPLE, biases=[0.75]*3, styles=[9]*3)

# --- Test 3: style variants (pretrained style vectors) ---
for style in [0, 2, 4, 6, 8, 12]:
    hand.write(
        filename=os.path.join(OUT_DIR, f"graves_style{style}.svg"),
        lines=SAMPLE, biases=[0.75]*3, styles=[style]*3,
    )

# --- Test 4: bias (sampling temperature) variants ---
for bias in [0.2, 0.5, 1.0]:
    hand.write(
        filename=os.path.join(OUT_DIR, f"graves_bias{bias}.svg"),
        lines=SAMPLE, biases=[bias]*3, styles=[9]*3,
    )

with open(os.path.join(OUT_DIR, "graves_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
print("DONE")
