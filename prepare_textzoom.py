"""Build train/validation OCR caches and supervised decisions from TextZoom train1."""

import csv
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import lmdb
from PIL import Image

from run_textzoom_pilot import CHECKPOINT_SHA256, DATABASE, DATA_DIR, ROOT, load_recognizer, measure
from vendor.crnn.local_demo import recognize_word

DESTINATION = ROOT / "training_data"
SPLIT_SEED = 499510
BLOCK_SIZE = 32
GUARD = 4
VALIDATION_BLOCKS = 50
VALIDATION_PER_BLOCK = 10
PENALTY = 0.05


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_split(total, pilot_ids):
    rng = random.Random(SPLIT_SEED)
    starts = []
    for start in range(1, total - BLOCK_SIZE + 2, BLOCK_SIZE):
        if pilot_ids.isdisjoint(range(start - GUARD, start + BLOCK_SIZE + GUARD)):
            starts.append(start)
    held = sorted(rng.sample(starts, VALIDATION_BLOCKS))
    excluded = set()
    val_ids = []
    for start in held:
        val_ids.extend(rng.sample(range(start, start + BLOCK_SIZE), VALIDATION_PER_BLOCK))
        excluded.update(range(start - GUARD, start + BLOCK_SIZE + GUARD))
    candidates = sorted(set(range(1, total + 1)) - excluded - pilot_ids)
    train_ids = sorted(pilot_ids.union(rng.sample(candidates, 3000 - len(pilot_ids))))
    assert excluded.isdisjoint(train_ids) and len(set(val_ids)) == 500
    return train_ids, sorted(val_ids), held


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    from textzoom_targets import write_action_targets
    from textzoom_baselines import write_baselines

    pilot_dir = ROOT / "pilot_200"
    pilot = read_csv(pilot_dir / "predictions.csv")
    pilot_meta = json.loads((pilot_dir / "run.json").read_text(encoding="utf-8"))
    assert sha256(DATABASE / "data.mdb") == pilot_meta["database_sha256"]
    assert sha256(ROOT / "pilot_transforms.py") == pilot_meta["transforms_sha256"]
    assert CHECKPOINT_SHA256 == pilot_meta["crnn_checkpoint_sha256"]
    pilot_ids = {int(row["image_id"]) for row in pilot}
    assert len(pilot_ids) == 200 and len(pilot) == 2000
    model = load_recognizer("cuda")
    with Image.open(DATA_DIR / "demo.png") as image:
        assert recognize_word(model, image) == "available"
    with lmdb.open(str(DATABASE), readonly=True, lock=False) as database:
        with database.begin() as tx:
            train, validation, held = make_split(int(tx.get(b"num-samples")), pilot_ids)
            image_ids = sorted(train + validation)
            rows = measure(model, tx, image_ids)
    expected = {(int(r["image_id"]), r["sequence"]): r["prediction"] for r in pilot}
    observed = {(r["image_id"], r["sequence"]): r["prediction"] for r in rows if r["image_id"] in pilot_ids}
    assert expected == observed, "Frozen OCR pipeline differs from the initial pilot."
    train_set = set(train)
    partitions = {"train": [], "validation": []}
    for row in rows:
        split = "train" if row["image_id"] in train_set else "validation"
        partitions[split].append(dict(split=split, **row))
    manifest = [{
        "split": "train" if i in train_set else "validation",
        "image_id": i, "block_start_id": ((i - 1) // BLOCK_SIZE) * BLOCK_SIZE + 1,
        "used_in_pilot": int(i in pilot_ids),
    } for i in image_ids]

    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        write_csv(stage / "split.csv", manifest)
        for split, subset in partitions.items():
            expected_count = 3000 if split == "train" else 500
            assert len(subset) == expected_count * 10
            write_csv(stage / f"{split}_ocr.csv", subset)
            count = write_action_targets(subset, stage / f"{split}_action_targets.csv", penalty=PENALTY)
            assert count == expected_count * 13
        write_baselines(partitions["train"], partitions["validation"], stage)
        metadata = {
            "source": "Official TextZoom train1 LMDB", "database_sha256": pilot_meta["database_sha256"],
            "source_url": pilot_meta["data_source"], "recognizer_url": pilot_meta["recognizer_source"],
            "checkpoint_sha256": CHECKPOINT_SHA256, "transforms_sha256": pilot_meta["transforms_sha256"],
            "seed": SPLIT_SEED, "train_count": len(train), "validation_count": len(validation),
            "block_size": BLOCK_SIZE, "guard_ids_each_side": GUARD, "held_block_start_ids": held,
            "validation_images_per_held_block": VALIDATION_PER_BLOCK,
            "split_rule": "All 200 pilot IDs in train. Validation drawn inside held-out contiguous ID blocks with no pilot. Training excludes all held blocks and their guards. No scene IDs available, so distinct scenes cannot be guaranteed.",
            "measurement": "Ten ordered sequences per image on original LR crops. Ground-truth labels, edit distances, best sequences and action targets are offline supervision or scoring only.",
            "actions": ["stop", "contrast", "denoise", "deskew"],
            "target": "Best attainable case-sensitive per-word Levenshtein distance / reference length + 0.05 per future preprocessing operation, up to two distinct operations total.",
            "action_penalty": PENALTY, "penalty_status": "Fixed initial training value",
            "model_selection": "Fixed and confidence-rule baselines fitted on training images; scored on held-out validation only.",
        }
        (stage / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        DESTINATION.mkdir(exist_ok=True)
        for file in sorted(stage.iterdir()):
            file.replace(DESTINATION / file.name)
    print(f"Prepared {len(train)} training images and {len(validation)} validation images.", flush=True)


if __name__ == "__main__":
    main()
