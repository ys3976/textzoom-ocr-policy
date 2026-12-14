"""Pack observed TextZoom decision states and their separate offline supervision."""

import csv
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import lmdb
import numpy as np
from PIL import Image

from pilot_transforms import contrast, denoise, deskew

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "training_data"
STATES = ("direct", "contrast", "denoise", "deskew")
ACTIONS = ("stop", *STATES[1:])
TRANSFORMS = (None, contrast, denoise, deskew)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def pack(split, ids, tx):
    count = len(ids) * len(STATES)
    image_ids = np.repeat(np.array(ids, dtype=np.int32), len(STATES))
    state_ids = np.tile(np.arange(len(STATES), dtype=np.uint8), len(ids))
    offsets = {image_id: index * len(STATES) for index, image_id in enumerate(ids)}
    images = np.empty((count, 1, 32, 100), dtype=np.uint8)
    context = np.zeros((count, 5), dtype=np.float32)
    context[:, 0] = np.nan
    context[:, 1] = np.where(state_ids == 0, 2, 1)
    for index in range(1, len(STATES)):
        context[:, index + 1] = state_ids == index

    # Model inputs come only from the LR image, OCR confidence and state history.
    for image_id, offset in offsets.items():
        blob = tx.get(f"image_lr-{image_id:09d}".encode())
        with Image.open(BytesIO(blob)) as image:
            gray = np.asarray(image.convert("RGB").convert("L"))
        for index, transform in enumerate(TRANSFORMS):
            variant = gray if transform is None else transform(gray)
            crop = Image.fromarray(variant).resize((100, 32), Image.Resampling.BILINEAR)
            images[offset + index, 0] = np.asarray(crop)

    for row in records(DATA / f"{split}_ocr.csv"):
        image_id = int(row["image_id"])
        if row["split"] != split or image_id not in offsets:
            raise ValueError(f"OCR sample is outside {split}: {image_id}")
        if row["sequence"] not in STATES:
            continue
        idx = offsets[image_id] + STATES.index(row["sequence"])
        score = float(row["confidence"])
        if not np.isnan(context[idx, 0]) or not 0 <= score <= 1:
            raise ValueError(f"Duplicate or invalid OCR confidence for {image_id}, {row['sequence']}")
        context[idx, 0] = score
    if not np.isfinite(context).all():
        raise ValueError(f"{split} has missing confidence values")

    # Ground-truth-dependent values stay in the cost matrix.
    costs = np.zeros((count, len(ACTIONS)), dtype=np.float32)
    legal = np.zeros(costs.shape, dtype=bool)
    for row in records(DATA / f"{split}_action_targets.csv"):
        image_id = int(row["image_id"])
        if row["split"] != split or image_id not in offsets:
            raise ValueError(f"Target sample is outside {split}: {image_id}")
        idx = offsets[image_id] + STATES.index(row["state"])
        act = ACTIONS.index(row["action"])
        value = float(row["target_cost"])
        if legal[idx, act] or not np.isfinite(value) or value < 0:
            raise ValueError(f"Duplicate or invalid action cost for {image_id}, {row['state']}")
        if int(row["remaining_steps"]) != context[idx, 1]:
            raise ValueError(f"Remaining step count differs for {image_id}, {row['state']}")
        legal[idx, act] = True
        costs[idx, act] = value
    expected = np.ones_like(legal)
    expected[:, 1:] = context[:, 2:] == 0
    if not np.array_equal(legal, expected):
        raise ValueError(f"{split} has missing or repeated-operation targets")

    arrays = dict(images=images, context=context, costs=costs, legal=legal,
                  image_ids=image_ids, state_ids=state_ids)
    with NamedTemporaryFile(dir=DATA, prefix=".states-", suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez_compressed(tmp_path, **arrays)
        with np.load(tmp_path, allow_pickle=False) as archive:
            for name, values in arrays.items():
                if not np.array_equal(archive[name], values):
                    raise ValueError(f"Archive verification failed for {name}")
        tmp_path.replace(DATA / f"{split}_states.npz")
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"{split}: {count} states, {legal.sum()} legal actions, "
          f"confidence {context[:, 0].min():.4f}..{context[:, 0].max():.4f}, "
          f"cost {costs[legal].min():.4f}..{costs[legal].max():.4f}")


def main():
    ids = {"train": [], "validation": []}
    for row in records(DATA / "split.csv"):
        ids[row["split"]].append(int(row["image_id"]))
    all_ids = ids["train"] + ids["validation"]
    if len(all_ids) != len(set(all_ids)) or len(ids["train"]) != 3000 or len(ids["validation"]) != 500:
        raise ValueError("Split manifest must contain 3,000 and 500 distinct image IDs")
    with lmdb.open(str(ROOT / "data" / "textzoom" / "train1"), readonly=True, lock=False) as db:
        with db.begin() as tx:
            for split, keys in ids.items():
                pack(split, sorted(keys), tx)


if __name__ == "__main__":
    main()
