"""OCR readability for the DiffusionPen paragraph outputs, same methodology
as ocr_test.py (tesseract --psm 6 + easyocr, word accuracy + recall vs the
blog sample text)."""
import json
import re
import subprocess
import sys

sys.path.insert(0, "/home/tarun/article/experiments")
from ocr_test import (  # noqa: E402
    SAMPLE_TEXT,
    SAMPLE_WORDS,
    word_accuracy,
    word_recall,
    tesseract_ocr,
    run_easyocr,
    easyocr_text,
)

OUT = "/home/tarun/article/experiments/out/diffusionpen"


def main():
    reader = run_easyocr()
    results = {}
    for name in ["diffusionpen_paragraph_s12", "diffusionpen_paragraph_s50"]:
        img = f"{OUT}/{name}.png"
        t_out = tesseract_ocr(img)
        e_out = easyocr_text(reader, img)
        results[name] = {
            "tesseract": {
                "text": t_out.strip(),
                "word_acc": round(word_accuracy(t_out, SAMPLE_WORDS), 3),
                "word_recall": round(word_recall(t_out, SAMPLE_WORDS), 3),
            },
            "easyocr": {
                "text": e_out.strip(),
                "word_acc": round(word_accuracy(e_out, SAMPLE_WORDS), 3),
                "word_recall": round(word_recall(e_out, SAMPLE_WORDS), 3),
            },
        }
        print(f"=== {name} ===")
        print(
            f"  tesseract acc={results[name]['tesseract']['word_acc']:.1%} "
            f"rec={results[name]['tesseract']['word_recall']:.1%}: {t_out.strip()[:160]}"
        )
        print(
            f"  easyocr   acc={results[name]['easyocr']['word_acc']:.1%} "
            f"rec={results[name]['easyocr']['word_recall']:.1%}: {e_out.strip()[:160]}"
        )

    with open(f"{OUT}/ocr_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
