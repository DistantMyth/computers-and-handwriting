"""OCR readability comparison: tesseract vs easyocr.

Ground truth is the SAMPLE text used for all generations. Measures
word-level accuracy after normalizing case and punctuation.
"""
import re
import subprocess
import json

OUT = "/home/tarun/article/experiments/out"

SAMPLE_TEXT = (
    "The quick brown fox jumps over the lazy dog and runs to the river. "
    "Handwriting is a continuous stream of strokes, not discrete letters, "
    "which makes it hard for computers to read and to write by hand."
)

SAMPLE_WORDS = re.findall(r"[a-zA-Z0-9']+", SAMPLE_TEXT.lower())

def normalize(text):
    return re.findall(r"[a-zA-Z0-9']+", text.lower())

def word_accuracy(recognized, truth):
    r = normalize(recognized)
    t = truth
    if not t:
        return 0.0
    correct = sum(1 for i, w in enumerate(r) if i < len(t) and w == t[i])
    return correct / len(t)

def word_recall(recognized, truth):
    """Bag-of-words recall: how many truth words appear anywhere in output."""
    r = normalize(recognized)
    t = list(truth)
    hits = 0
    for w in r:
        if w in t:
            hits += 1
            t.remove(w)
    return hits / len(truth) if truth else 0.0

def tesseract_ocr(img_path):
    r = subprocess.run(
        ["tesseract", img_path, "-", "--psm", "6"],
        capture_output=True, text=True,
    )
    return r.stdout

def run_easyocr():
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return reader

def easyocr_text(reader, img_path):
    res = reader.readtext(img_path, detail=0, paragraph=False)
    return " ".join(res)

def main():
    reader = run_easyocr()
    results = {}
    for name in ["graves_default", "graves_bias1.0", "font_caveat", "font_typed"]:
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
        print(f"  tesseract acc={results[name]['tesseract']['word_acc']:.1%} rec={results[name]['tesseract']['word_recall']:.1%}: {t_out.strip()[:200]}")
        print(f"  easyocr   acc={results[name]['easyocr']['word_acc']:.1%} rec={results[name]['easyocr']['word_recall']:.1%}: {e_out.strip()[:200]}")

    with open(f"{OUT}/ocr_results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
