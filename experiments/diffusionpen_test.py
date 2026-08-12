"""DiffusionPen end-to-end inference from the released Hugging Face weights.

This solves the "research-pipeline-bound" packaging problem: the released
checkpoint's own sampling path wants raw IAM word PNGs under ./iam_data/words,
which are NOT shipped. But the release DOES ship saved_iam_data/train_word_IAM.pt
(the IAM words preprocessed exactly the way the sampling code preprocesses them:
resize to height 64, pad to 256). So we source the 5 reference style images per
writer from the shipped .pt instead of re-downloading IAM.

Runs on GPU (RTX 4050, 6 GB). Outputs go to experiments/out/diffusionpen/.
"""
import argparse
import io
import json
import os
import random
import sys
import time

os.environ.setdefault("HF_HOME", "/home/tarun/article/experiments/hf_cache")

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms
from diffusers import AutoencoderKL, DDIMScheduler
from transformers import CanineModel, CanineTokenizer

REPO = "/home/tarun/article/experiments/DiffusionPen"
OUT = "/home/tarun/article/experiments/out/diffusionpen"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, REPO)

from unet import UNetModel  # noqa: E402
from feature_extractor import ImageEncoder  # noqa: E402

DEVICE = os.environ.get("DP_DEVICE", "cuda:0")  # "cpu" works too
STEPS = 50  # matches release sampling path (train.py sampling())
MAX_LEN = 40  # matches release sampling path (train.py sampling())


def timestr(t):
    return f"{t:.1f}s"


def load_models():
    t0 = time.time()
    # --- text encoder (CANINE) ---
    tokenizer = CanineTokenizer.from_pretrained("google/canine-c")
    text_encoder = CanineModel.from_pretrained("google/canine-c")
    text_encoder.eval()
    print(f"CANINE loaded ({time.time()-t0:.1f}s)", flush=True)

    # --- style extractor: MobileNetV2 (timm), num_classes=0, global_pool=max ---
    t0 = time.time()
    style_extractor = ImageEncoder(
        model_name="mobilenetv2_100", num_classes=0, pretrained=False, trainable=True
    )
    sd = torch.load(
        f"{REPO}/style_models/iam_style_diffusionpen.pth", map_location="cpu"
    )
    model_dict = style_extractor.state_dict()
    sd = {k: v for k, v in sd.items() if k in model_dict and model_dict[k].shape == v.shape}
    model_dict.update(sd)
    style_extractor.load_state_dict(model_dict)
    style_extractor.eval()
    print(
        f"style extractor loaded ({time.time()-t0:.1f}s, {len(sd)}/{len(model_dict)} keys)",
        flush=True,
    )

    # --- UNet (latent, 320-wide, 339 style classes, CANINE text encoder) ---
    t0 = time.time()
    args = argparse.Namespace(interpolation=False, mix_rate=None)
    unet = UNetModel(
        image_size=(64, 256),
        in_channels=4,
        model_channels=320,
        out_channels=4,
        num_res_blocks=1,
        attention_resolutions=(1, 1),
        channel_mult=(1, 1),
        num_heads=4,
        num_classes=339,
        context_dim=320,
        vocab_size=80,
        text_encoder=text_encoder,
        args=args,
    )
    ckpt = torch.load(
        f"{REPO}/diffusionpen_iam_model_path/models/ema_ckpt.pt", map_location="cpu"
    )
    # outer DataParallel wrapper, then the CANINE text encoder has its own inner
    # DataParallel wrapper (text_encoder.module.* -> text_encoder.*)
    ckpt = {k.replace("module.", "", 1): v for k, v in ckpt.items()}
    ckpt = {k.replace("text_encoder.module.", "text_encoder.", 1): v for k, v in ckpt.items()}
    missing, unexpected = unet.load_state_dict(ckpt, strict=False)
    print(
        f"unet loaded ({time.time()-t0:.1f}s), missing {len(missing)}, unexpected {len(unexpected)}",
        flush=True,
    )
    if missing:
        print("  missing keys sample:", missing[:5], flush=True)
    if unexpected:
        print("  unexpected keys sample:", unexpected[:5], flush=True)
    unet.eval()

    # --- VAE + DDIM scheduler from stable-diffusion-v1-5 ---
    t0 = time.time()
    vae = AutoencoderKL.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="vae"
    )
    vae.eval()
    scheduler = DDIMScheduler.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="scheduler"
    )
    print(f"VAE + scheduler loaded ({time.time()-t0:.1f}s)", flush=True)

    for m in (unet, text_encoder, vae, style_extractor):
        m.to(DEVICE)
        m.requires_grad_(False)
    return tokenizer, text_encoder, unet, vae, scheduler, style_extractor





TRANSFORM = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
)


def load_iam_data():
    """Load style references: compact cache when available, else the 5.3 GB raw
    pickle (slow, one-time)."""
    t0 = time.time()
    cache_path = f"{OUT}/iam_cache.pt"
    if os.path.exists(cache_path):
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        n = sum(len(v) for v in data.values())
        print(
            f"IAM style cache loaded: {len(data)} writers / {n} refs in {time.time()-t0:.1f}s",
            flush=True,
        )
        return data
    data = torch.load(
        f"{REPO}/saved_iam_data/train_word_IAM.pt", map_location="cpu", weights_only=False
    )
    print(
        f"IAM train data loaded: {len(data)} words, {time.time()-t0:.1f}s", flush=True
    )
    return data


def style_images_for(data, style_id, n=5, seed=0):
    """n reference words for this writer. Works on the compact cache
    {writer_id: [(jpeg_bytes, transcription, path), ...]} or the raw pickle
    list of (PIL image, transcription, writer_id, path)."""
    rng = random.Random(seed)
    if isinstance(data, dict):
        entries = data.get(style_id, [])
        pool = [e for e in entries if len(e[1]) > 3] or entries
        chosen = rng.sample(pool, min(n, len(pool)))
        imgs = [Image.open(io.BytesIO(c[0])).convert("RGB") for c in chosen]
        return imgs, [c[1] for c in chosen], [c[2] for c in chosen]
    pool = [d for d in data if d[2] == style_id and len(d[1]) > 3]
    if len(pool) < n:
        pool = [d for d in data if d[2] == style_id]
    chosen = rng.sample(pool, n)
    imgs = [c[0].convert("RGB") for c in chosen]
    return imgs, [c[1] for c in chosen], [c[3] for c in chosen]


def sample_word(model, vae, scheduler, tokenizer, style_extractor, style_imgs, word,
                seed=0, steps=STEPS):
    """Generate one 64x256 word image; returns PIL image (RGB)."""
    model.eval()
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        style_t = torch.stack([TRANSFORM(im) for im in style_imgs]).to(DEVICE)  # [5,3,64,256]
        style_feat = style_extractor(style_t)  # [5,1280]
        text_t = tokenizer(
            word, padding="max_length", truncation=True,
            return_tensors="pt", max_length=MAX_LEN,
        ).to(DEVICE)
        x = torch.randn((1, 4, 8, 32), device=DEVICE)
        scheduler.set_timesteps(steps)
        for tstep in scheduler.timesteps:
            t = (torch.ones(1) * tstep.item()).long().to(DEVICE)
            residual = model(x, t, text_t, None, style_extractor=style_feat)
            x = scheduler.step(residual, tstep, x).prev_sample
        latents = 1 / 0.18215 * x
        img = vae.decode(latents).sample
        img = (img / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((img * 255).astype(np.uint8))


def crop_whitespace(img):
    """Crop to ink bounding box (same idea as repo's crop_whitespace_width)."""
    import cv2

    gray = np.array(img.convert("L"))
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(th))
    return img.crop((x, y, x + w, y + h))


def save_word_grid(imgs, path, cols=5):
    gap = 8
    w = max(i.width for i in imgs)
    h = max(i.height for i in imgs)
    rows = (len(imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w + (cols + 1) * gap, rows * h + (rows + 1) * gap), (245, 245, 245))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        canvas.paste(im, (gap + c * (w + gap), gap + r * (h + gap)))
    canvas.save(path)
    return canvas


PUNCTUATION = {".", ",", ";", ":", "!", "?"}


def assemble_paragraph(word_imgs, words, max_line_width=900, max_height=64):
    """Word-by-word assembly ported 1:1 from the repo's paragraph sampling
    (train.py sampling_mode='paragraph'): every line starts with the 16 px gap,
    words taller than max_height are clamped to max_height-4 so all lines are
    the same height, and each line is padded to max_line_width + leading gap."""
    longest = max(len(w) for w in words)
    max_w = max(w.width for w, lw in zip(word_imgs, words) if len(lw) == longest)
    avg_char_width = max_w / longest

    padded = []
    for word, img in zip(words, word_imgs):
        arr = np.array(crop_whitespace(img).convert("L"))
        asr = arr.shape[1] / arr.shape[0]
        s_w = int(avg_char_width * len(word))
        s_h = int(s_w / asr)
        im = Image.fromarray(arr).resize((s_w, s_h))
        if word in PUNCTUATION:
            ap = im.width / im.height
            h = 5 if word == "." else 13
            im = im.resize((int(h * ap), h))
            pad_bottom = 10
            pad_top = max_height - im.height - pad_bottom
            padded.append(
                np.pad(np.array(im), ((pad_top, pad_bottom), (0, 0)),
                       mode="constant", constant_values=255)
            )
        else:
            if im.height < max_height:
                pad = (max_height - im.height) // 2
                padded.append(
                    np.pad(np.array(im),
                           ((pad, max_height - im.height - pad), (0, 0)),
                           mode="constant", constant_values=255)
                )
            else:
                im = im.resize((int(max_height * asr) - 4, max_height - 4))
                pad = (max_height - im.height) // 2
                padded.append(
                    np.pad(np.array(im),
                           ((pad, max_height - im.height - pad), (0, 0)),
                           mode="constant", constant_values=255)
                )

    gap = np.ones((max_height, 16), dtype=np.uint8) * 255
    lines, line_img, cur_w = [], gap, 0
    for arr in padded:
        img_w = arr.shape[1] + gap.shape[1]
        if cur_w + img_w < max_line_width:
            line_img = np.concatenate((line_img, arr, gap), axis=1)
            cur_w += img_w
        else:
            rem = max_line_width - cur_w
            line_img = np.concatenate(
                (line_img, np.ones((max_height, rem), np.uint8) * 255), axis=1
            )
            lines.append(line_img)
            line_img = np.concatenate((gap, arr, gap), axis=1)
            cur_w = img_w
    if cur_w > 0:
        rem = max_line_width - cur_w
        line_img = np.concatenate(
            (line_img, np.ones((max_height, rem), np.uint8) * 255), axis=1
        )
        lines.append(line_img)
    return Image.fromarray(np.concatenate(lines, axis=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--styles", type=str, default="0,12,100,200,300")
    parser.add_argument("--paragraph-style", type=int, default=12)
    parser.add_argument("--second-style", type=int, default=50)
    parser.add_argument("--words", type=str,
                        default="text,word,quick,brown,fox")
    args = parser.parse_args()

    styles = [int(s) for s in args.styles.split(",")]

    tokenizer, text_encoder, unet, vae, scheduler, style_extractor = load_models()
    data = load_iam_data()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    results = {"device": DEVICE, "steps": STEPS, "styles": {}, "paragraphs": {}, "load_vram_gb": None}

    # ---------- style grids: the word "text" in N styles ----------
    for s in styles:
        imgs, trans, paths = style_images_for(data, s, n=5)
        ref = [Image.open(p) if os.path.exists(p) else im for p, im in zip(paths, imgs)]
        t0 = time.time()
        out = sample_word(unet, vae, scheduler, tokenizer, style_extractor, imgs, "text", seed=s)
        dt = time.time() - t0
        out.save(f"{OUT}/diffusionpen_text_style{s}.png")
        save_word_grid([im.resize((256, 64)) for im in imgs[:5]],
                       f"{OUT}/style_refs_style{s}.png")
        results["styles"][str(s)] = {"seconds": round(dt, 2), "refs": trans}
        print(f"style {s}: 'text' in {dt:.1f}s", flush=True)

    # ---------- paragraph in the blog's sample text ----------
    sample_text = (
        "The quick brown fox jumps over the lazy dog and runs to the river. "
        "Handwriting is a continuous stream of strokes, not discrete letters, "
        "which makes it hard for computers to read and to write by hand."
    )
    words_dir = f"{OUT}/words"
    os.makedirs(words_dir, exist_ok=True)
    for style_id, tag in [(args.paragraph_style, "s12"), (args.second_style, "s50")]:
        imgs, trans, paths = style_images_for(data, style_id, n=5)
        words = sample_text.split()
        outs, times = [], []
        for i, w in enumerate(words):
            wpath = f"{words_dir}/{tag}_{i:02d}_{w}.png"
            if os.path.exists(wpath):
                outs.append(Image.open(wpath).convert("RGB"))
                times.append(0.0)
                continue
            t0 = time.time()
            outs.append(sample_word(unet, vae, scheduler, tokenizer, style_extractor, imgs, w, seed=i))
            times.append(time.time() - t0)
            outs[-1].save(wpath)
        para = assemble_paragraph(outs, words)
        para.save(f"{OUT}/diffusionpen_paragraph_{tag}.png")
        results["paragraphs"][tag] = {
            "style": style_id,
            "per_word_s": [round(t, 2) for t in times],
            "total_s": round(sum(times), 1),
            "words": words,
        }
        print(f"paragraph {tag}: {sum(times):.1f}s for {len(words)} words", flush=True)

    if torch.cuda.is_available():
        results["load_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    else:
        results["load_vram_gb"] = None
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("peak VRAM during run:", results["load_vram_gb"], "GB", flush=True)
    print("saved outputs in", OUT, flush=True)


if __name__ == "__main__":
    main()
