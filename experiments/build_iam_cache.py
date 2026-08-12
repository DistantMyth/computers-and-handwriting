"""One-time job: build a compact style-reference cache from the 5.3 GB
saved_iam_data/train_word_IAM.pt pickle.

torch.load() reads the whole 5.3 GB file into RAM before unpickling and OOMs
on this 15 GB machine (only ~6 GB free).  Instead we stream the pickle with a
custom Unpickler that processes each word as it unpickles and immediately
discards the decoded PIL image, keeping only the handful of JPEG references we
need for style conditioning.  Peak RSS stays ~1 GB.

Output: out/diffusionpen/iam_cache.pt -> {writer_id: [(jpeg_bytes, trans, path), ...]}
"""
import importlib
import io
import os
import pickle
import time
import types
import zipfile

import torch  # noqa: F401  (ensures torch modules importable during find_class)
from PIL import Image

OUT = "/home/tarun/article/experiments/out/diffusionpen"
SRC = "/home/tarun/article/experiments/DiffusionPen/saved_iam_data/train_word_IAM.pt"
os.makedirs(OUT, exist_ok=True)

KEEP_PER_WRITER = 8

# The pickler memoizes EVERY saved object; the default memo would pin all
# 52k images in RAM.  But only a few object kinds are ever BINGET'd again:
# classes/functions/descriptors (e.g. PIL's image constructor, str.encode)
# and short shared strings.  Per-word data (images, their state lists,
# long strings) is unique, so we simply never store it in the memo.
_MEMO_KEEP = (
    type,
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodType,
    types.MethodDescriptorType,
    types.ClassMethodDescriptorType,
    types.WrapperDescriptorType,
    types.ModuleType,
)


def _memo_worthy(value):
    if isinstance(value, _MEMO_KEEP):
        return True
    if isinstance(value, (str, bytes)) and len(value) <= 4096:
        return True
    return False


class StreamingUnpickler(pickle._Unpickler):
    """Unpickle a top-level list, handing each element to sink() as it is
    appended, and drop the list contents so memory stays bounded.
    (Subclass of pickle._Unpickler: the pure-Python implementation, which
    exposes dispatch; the C _pickle.Unpickler does not.)"""

    def __init__(self, f, sink):
        super().__init__(f)
        self.sink = sink
        self.memo_misses = 0

    def _store(self, key, value):
        if _memo_worthy(value):
            self.memo[key] = value

    def load_binput(self):
        i = self.read(1)[0]
        if i < 0:
            raise ValueError("negative BINPUT argument")
        self._store(i, self.stack[-1])

    def load_long_binput(self):
        (i,) = pickle.unpack("<I", self.read(4))
        if i > pickle.maxsize:
            raise ValueError("negative LONG_BINPUT argument")
        self._store(i, self.stack[-1])

    def load_memoize(self):
        self._store(len(self.memo), self.stack[-1])

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (AttributeError, ModuleNotFoundError):
            m = importlib.import_module(module)
            return getattr(m, name)

    def load_append(self):
        stack = self.stack
        value = stack.pop()
        lst = stack[-1]
        lst.append(value)
        # Only intercept appends into the TOP-LEVEL list (stack depth 1).
        # Nested lists (e.g. PIL Image __getstate__ returns a list) must
        # keep their contents intact for load_build.
        if len(stack) == 1:
            self.sink(value)
            lst.clear()  # we only need the items as they stream by

    def load_appends(self):
        items = self.pop_mark()
        lst = self.stack[-1]
        lst.extend(items)
        if len(self.stack) == 1:
            for v in items:
                self.sink(v)
            # free references as soon as the batch is consumed
            del items[:]
            lst.clear()

    def load_binget(self):
        i = self.read(1)[0]
        try:
            self.append(self.memo[i])
        except KeyError:
            self.memo_misses += 1
            self.append(None)  # only un-stored unique data, never re-used

    def load_long_binget(self):
        (i,) = pickle.unpack("<I", self.read(4))
        try:
            self.append(self.memo[i])
        except KeyError:
            self.memo_misses += 1
            self.append(None)

    dispatch = dict(pickle._Unpickler.dispatch)
    # dispatch keys are ints (opcode bytes); pickle.APPEND etc. are bytes
    dispatch[pickle.APPEND[0]] = load_append
    dispatch[pickle.APPENDS[0]] = load_appends
    dispatch[pickle.BINGET[0]] = load_binget
    dispatch[pickle.LONG_BINGET[0]] = load_long_binget
    dispatch[pickle.BINPUT[0]] = load_binput
    dispatch[pickle.LONG_BINPUT[0]] = load_long_binput
    dispatch[pickle.MEMOIZE[0]] = load_memoize


def main():
    t0 = time.time()
    cache = {}  # writer_id -> list of (jpeg_bytes, trans, path)
    counts = {}

    def sink(item):
        img, trans, wid, path = item
        if len(trans) <= 3:
            return
        if len(cache.get(wid, ())) >= KEEP_PER_WRITER:
            return
        buf = io.BytesIO()
        img.convert("L").save(buf, format="JPEG", quality=90)
        cache.setdefault(wid, []).append((buf.getvalue(), trans, path))
        counts[wid] = counts.get(wid, 0) + 1

    # torch.save writes a ZIP archive whose data.pkl holds the pickled object
    # stream (no external storage entries here).  Stream it straight from the
    # zip entry so we never buffer the 5.3 GB in RAM.
    with zipfile.ZipFile(SRC) as z:
        pkl_names = [n for n in z.namelist() if n.endswith("data.pkl")]
        if not pkl_names:
            raise RuntimeError(f"no data.pkl entry in {SRC}: {z.namelist()[:10]}")
        info = z.getinfo(pkl_names[0])
        print(
            f"streaming {info.file_size/1e9:.2f} GB pickle from zip entry {info.filename}",
            flush=True,
        )
        with z.open(info) as f:
            u = StreamingUnpickler(f, sink)
            try:
                top = u.load()
            except Exception as e:  # noqa: BLE001
                print(f"streaming unpickle failed: {e!r}", flush=True)
                raise
            print(f"top-level object type: {type(top).__name__}", flush=True)

    n_refs = sum(len(v) for v in cache.values())
    with open(f"{OUT}/iam_cache.pt", "wb") as f:
        torch.save(cache, f)
    print(
        f"cache saved: {len(cache)} writers, {n_refs} refs, "
        f"{(os.path.getsize(f'{OUT}/iam_cache.pt')/1e6):.1f} MB, "
        f"wall {time.time()-t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
