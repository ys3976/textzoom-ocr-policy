"""Run one TextZoom crop through the real PARSeq policy and save its trace."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import lmdb
import numpy as np
import torch
from PIL import Image

from backbone_study.parseq_adapter import load_reader
from deep_study.measure import apply_operation
from deep_study.recognize import CHECKPOINT, recognize_crop
from pilot_transforms import _correction_angle
from textzoom_policy import load_policy


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo_run"))
    parser.add_argument("--id", type=int, default=642, help="Medium split, one-based ID")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    if not 1 <= args.id <= 1411:
        parser.error("Expected a medium image ID between 1 and 1411.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(2)
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Please use --device cpu.")
    source = Path("data/textzoom/test/medium")
    shard = source / "data.mdb"
    if not shard.is_file():
        raise SystemExit("Run python fetch_assets.py --group medium first.")
    if digest(shard) != "09c1c5566d9c5a14b1fc4fcc262f205b890d6cbc0f4c375b9ad25ce1e5bbe736":
        raise ValueError("Unexpected TextZoom medium shard.")
    if digest(CHECKPOINT) != "1ab58cf64b4c7a0b93bdfb551b9e8388a79a137b366ef9e74f88dac51d06adc0":
        raise ValueError("This example requires the archived seed-17 visual checkpoint.")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"TextZoom medium #{args.id} on {device}", flush=True)
    key = f"{args.id:09d}".encode()
    with lmdb.open(str(source), readonly=True, lock=False) as db:
        with db.begin() as tx:
            raw = tx.get(b"image_lr-" + key)
        with Image.open(BytesIO(raw)) as original:
            crop = original.convert("RGB")
        crop.save(args.output / "input.png")
        print(f"Input crop: {crop.width} x {crop.height} pixels", flush=True)
        # Only the unlabelled crop and frozen models enter the recognizer.
        reader = load_reader(device=device)
        policy = load_policy(CHECKPOINT, reader.device)
        result = recognize_crop(crop, reader, policy)
        # Reconstruct only the chosen views for inspection after prediction.
        frames = [{"image": "input.png"}]
        for index, action in enumerate(result["operations"], 1):
            frame = {"image": f"step_{index}_{action}.png"}
            if action == "deskew":
                frame["degrees"] = int(_correction_angle(np.asarray(crop.convert("L"))))
            crop = apply_operation(crop, action)
            crop.save(args.output / frame["image"])
            frames.append(frame)
        assert len(frames) == len(result["trace"])
        for i, step in enumerate(result["trace"], 1):
            print(f"Read {i}: {step['prediction']!r}, confidence {step['confidence']:.6f}, "
                  f"action {step['decision']}", flush=True)
        print(f"Output: {result['word']!r}", flush=True)
        # Open a separate transaction for the reference only after inference.
        with db.begin() as tx:
            reference = tx.get(b"label-" + key).decode("utf-8")
    report = {"split": "medium", "image_id": args.id, "device": str(reader.device),
              "input_size": list(crop.size), "views": frames, **result,
              "reference": reference, "exact": result["word"] == reference}
    print(f"Reference: {reference!r}, exact match: {report['exact']}", flush=True)
    (args.output / "trace.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
