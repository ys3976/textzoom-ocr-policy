"""Run the 200-image preprocessing pilot using the frozen upstream CRNN."""

import csv
import hashlib
import json
import math
import platform
import random
from io import BytesIO
from itertools import permutations
from pathlib import Path

import cv2
import lmdb
import numpy as np
import torch
from PIL import Image

from pilot_summary import edit_distance, write_summary
from pilot_transforms import contrast, denoise, deskew
from vendor.crnn.local_demo import DATA_DIR, CHECKPOINT_SHA256, load_recognizer, recognize_word
from vendor.crnn.dataset import resizeNormalize
from vendor.crnn.utils import strLabelConverter

ROOT = Path(__file__).resolve().parent
DATABASE = ROOT / "data" / "textzoom" / "train1"
OUTPUT = ROOT / "pilot_200"
SEED = 4995
SAMPLE_SIZE = 200
OPERATIONS = {"contrast": contrast, "denoise": denoise, "deskew": deskew}
ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"
RESIZE = resizeNormalize((100, 32))
DECODE = strLabelConverter(ALPHABET)


def make_variants(gray):
    variants = {"direct": gray}
    for name, operation in OPERATIONS.items():
        variants[name] = operation(gray)
    for first, second in permutations(OPERATIONS, 2):
        variants[f"{first}+{second}"] = OPERATIONS[second](variants[first])
    return variants


@torch.inference_mode()
def read_variants(model, variants):
    images = torch.stack([RESIZE(Image.fromarray(gray)) for gray in variants.values()])
    probabilities = model(images.to("cuda")).softmax(dim=2)
    scores, tokens = probabilities.max(dim=2)
    for name, path, probs in zip(variants, tokens.T.cpu(), scores.T.cpu()):
        prediction = DECODE.decode(path, torch.IntTensor([len(path)]))
        starts = torch.cat([torch.tensor([True]), path[1:] != path[:-1]])
        emitted = probs[(path != 0) & starts]
        confidence = math.exp(emitted.log().mean().item()) if len(emitted) else 0.0
        yield name, prediction, confidence


def measure(model, transaction, image_ids):
    rows = []
    for number, image_id in enumerate(image_ids, start=1):
        label = transaction.get(f"label-{image_id:09d}".encode()).decode("utf-8")
        image_bytes = transaction.get(f"image_lr-{image_id:09d}".encode())
        with Image.open(BytesIO(image_bytes)) as source:
            gray = np.asarray(source.convert("RGB").convert("L"))
        variants = make_variants(gray)
        for name, prediction, confidence in read_variants(model, variants):
            if name == "direct" and number <= 10:
                assert prediction == recognize_word(model, Image.fromarray(gray))
            rows.append({
                "image_id": image_id, "sequence": name, "label": label,
                "prediction": prediction, "confidence": round(confidence, 8),
                "strict_match": int(prediction == label),
                "casefold_match": int(prediction.casefold() == label.casefold()),
                "strict_edits": edit_distance(label, prediction),
                "casefold_edits": edit_distance(label.casefold(), prediction.casefold()),
                "pixels_changed_vs_direct": int(not np.array_equal(gray, variants[name])),
            })
        if number % 50 == 0:
            print(f"Measured {number}/{len(image_ids)} images.", flush=True)
    return rows


def main():
    model = load_recognizer("cuda")
    with Image.open(DATA_DIR / "demo.png") as demo:
        assert recognize_word(model, demo) == "available"
    with lmdb.open(str(DATABASE), readonly=True, lock=False) as database:
        with database.begin() as transaction:
            total = int(transaction.get(b"num-samples"))
            image_ids = sorted(random.Random(SEED).sample(range(1, total + 1), SAMPLE_SIZE))
            rows = measure(model, transaction, image_ids)

    OUTPUT.mkdir(exist_ok=True)
    write_summary(rows, OUTPUT)
    with (OUTPUT / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "split": "TextZoom official train1, LR only; no test images",
        "data_source": "https://github.com/WenjiaWang0312/TextZoom",
        "recognizer_source": "https://github.com/meijieru/crnn.pytorch/tree/3cc7904c5ba20b18fcdc2d02ac2b24a9be9eafaf",
        "database_sha256": hashlib.sha256((DATABASE / "data.mdb").read_bytes()).hexdigest(),
        "crnn_checkpoint_sha256": CHECKPOINT_SHA256,
        "population": total, "sample_size": SAMPLE_SIZE, "seed": SEED,
        "sampling": "random.Random(seed).sample without replacement over one-based IDs, then sorted",
        "sequences": list(dict.fromkeys(row["sequence"] for row in rows)),
        "preprocessing": "Native-resolution, 8-bit grayscale. See pilot_transforms.py for the fixed parameters. All variants then use upstream resizeNormalize((100, 32)).",
        "transforms_sha256": hashlib.sha256((ROOT / "pilot_transforms.py").read_bytes()).hexdigest(),
        "decoding": "Upstream greedy CTC decoding. Confidence is the geometric mean of the max softmax probabilities at emitted character starts (0 for empty output).",
        "normalization": "Strict matches preserve case and punctuation. Casefold matches retain punctuation and whitespace.",
        "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "pytorch": str(torch.__version__), "cuda": torch.version.cuda, "opencv": cv2.__version__,
    }
    (OUTPUT / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} paired observations to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
