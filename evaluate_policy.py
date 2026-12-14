"""Score frozen TextZoom policies by replaying their chosen paths through the frozen OCR."""

import csv
import hashlib
import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import lmdb
import numpy as np
import torch
from PIL import Image

from pack_policy_data import STATES
from pilot_summary import edit_distance
from run_textzoom_pilot import make_variants, read_variants
from textzoom_policy import load_policy
from vendor.crnn.local_demo import DATA_DIR, load_recognizer, recognize_word

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "training_data"
RESULTS = ROOT / "policy_results"
TEST = ROOT / "data" / "textzoom" / "test"
MODES = (("strict", str), ("casefold", str.casefold))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_validation(checkpoint, row):
    """Verify archived runs by digest and newly trained runs by their local totals."""
    values = tuple(int(row[key]) for key in ("strict_correct", "strict_character_edits", "total_operations"))
    if "validation_sha256" in checkpoint:
        encoded = ",".join(map(str, values)).encode("ascii")
        ok = hashlib.sha256(encoded).hexdigest() == checkpoint["validation_sha256"]
    else:
        ok = values == tuple(int(checkpoint[k]) for k in ("strict_correct", "strict_edits", "total_operations"))
    if not ok:
        raise ValueError(f"Validation rollout failed to reproduce {checkpoint['path']}")


def frozen_models():
    manifest = json.loads((RESULTS / "freeze.json").read_text(encoding="utf-8-sig"))
    models = {}
    assert manifest["primary_seed"] == 17
    for item in manifest["checkpoints"]:
        key = (item["variant"], int(item["seed"]))
        path = ROOT / item["path"]
        assert digest(path) == item["sha256"] and key not in models
        models[key] = load_policy(path, "cuda").eval()
    assert set(models) == {(model, seed) for model in ("visual", "context") for seed in (17, 29, 43)}
    return models


def validation_inputs():
    groups = defaultdict(dict)
    for row in read_csv(DATA / "validation_ocr.csv"):
        groups[int(row["image_id"])][row["sequence"]] = {
            "prediction": row["prediction"], "confidence": float(row["confidence"]),
            "label": row["label"],
        }
    with np.load(DATA / "validation_states.npz", allow_pickle=False) as archive:
        ids, images, context = archive["image_ids"], archive["images"], archive["context"]
        assert len(groups) == 500 and np.array_equal(ids, np.repeat(sorted(groups), 4))
        assert np.array_equal(archive["state_ids"], np.tile(np.arange(4), len(groups)))
    return groups, images, context


def official_inputs(shard, recognizer):
    path = TEST / shard["split"]
    assert digest(path / "data.mdb") == shard["sha256"]
    count = shard["samples"]
    images = np.empty((count, 4, 1, 32, 100), dtype=np.uint8)
    context = np.zeros((count, 4, 5), dtype=np.float32)
    context[:, :, 1] = [2, 1, 1, 1]
    context[:, 1:, 2:] = np.eye(3, dtype=np.float32)
    groups = {}
    with lmdb.open(str(path), readonly=True, lock=False) as db, db.begin() as tx:
        assert int(tx.get(b"num-samples")) == count
        for index in range(1, count + 1):
            key = f"{index:09d}".encode()
            label = tx.get(b"label-" + key).decode("utf-8")
            with Image.open(BytesIO(tx.get(b"image_lr-" + key))) as source:
                gray = np.asarray(source.convert("RGB").convert("L"))
            variants = make_variants(gray)
            # All methods share these counterfactual OCR outcomes. Policies only
            # see the current state; labels and alternative outcomes are for scoring.
            group = {}
            for name, prediction, confidence in read_variants(recognizer, variants):
                group[name] = {"prediction": prediction, "confidence": round(confidence, 8), "label": label}
            groups[index] = group
            for state_id, state in enumerate(STATES):
                current = Image.fromarray(variants[state])
                images[index - 1, state_id, 0] = current.resize((100, 32), Image.Resampling.BILINEAR)
                context[index - 1, state_id, 0] = group[state]["confidence"]
            if index % 500 == 0:
                print(f"{shard['split']}: measured {index}/{count} images", flush=True)
    return groups, images.reshape(-1, 1, 32, 100), context.reshape(-1, 5)


@torch.inference_mode()
def policy_paths(model, images, context):
    choices = []
    for start in range(0, len(images), 128):
        image = torch.from_numpy(images[start:start + 128]).to("cuda", torch.float32) / 127.5 - 1
        aux = torch.from_numpy(context[start:start + 128]).to("cuda")
        costs = model(image, aux)
        if costs.shape != (len(image), 4) or not torch.isfinite(costs).all():
            raise ValueError("Policy produced invalid action costs")
        legal = torch.cat((torch.ones_like(aux[:, :1]), 1 - aux[:, 2:]), dim=1).bool()
        choices.extend(costs.masked_fill(~legal, torch.inf).argmin(dim=1).tolist())
    paths = []
    for root, *after_single in np.asarray(choices).reshape(-1, 4):
        if root == 0:
            paths.append("direct")
            continue
        second = after_single[root - 1]
        assert root != second
        paths.append(STATES[root] if second == 0 else f"{STATES[root]}+{STATES[second]}")
    return paths


def outgoing_paths(groups, images, context, methods, models):
    direct_scores = [groups[i]["direct"]["confidence"] for i in sorted(groups)]
    paths = {}
    for row in methods:
        threshold = row["threshold_below"]
        seq = row["fitted_sequence"]
        paths[(row["method"], "")] = [
            seq if not threshold or score < float(threshold) else "direct" for score in direct_scores
        ]
    # Match the training implementation's policy precision, then restore the OCR
    # implementation's settings before preparing another split.
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            for key, model in models.items():
                paths[key] = policy_paths(model, images, context)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    return paths


def score_choices(split, groups, paths):
    records = []
    ids = sorted(groups)
    for (method, seed), sequences in paths.items():
        for index, sequence in zip(ids, sequences, strict=True):
            group = groups[index]
            raw, selected = group["direct"], group[sequence]
            assert raw["label"] == selected["label"]
            prediction, label = selected["prediction"], raw["label"]
            row = {
                "split": split, "image_id": index, "method": method, "seed": seed,
                "sequence": sequence, "operations": 0 if sequence == "direct" else 1 + sequence.count("+"),
                "label": label, "direct_prediction": raw["prediction"], "prediction": prediction,
                "direct_confidence": raw["confidence"], "selected_confidence": selected["confidence"],
            }
            for mode, normalize in MODES:
                row[f"{mode}_edits"] = edit_distance(normalize(label), normalize(prediction))
            records.append(row)
    return records


def summarize(records, pooled):
    by = defaultdict(list)
    for row in records:
        by[row["split"], row["method"], row["seed"]].append(row)
        if pooled:
            by["pooled", row["method"], row["seed"]].append(row)
    report = []
    for (split, method, seed), rows in by.items():
        count = len(rows)
        operations = sum(r["operations"] for r in rows)
        stats = {
            "split": split, "method": method, "seed": seed, "images": count,
            "total_operations": operations, "average_operations": operations / count,
            "stop_rate": sum(r["operations"] == 0 for r in rows) / count,
        }
        for mode, normalize in MODES:
            statuses = [(normalize(r["prediction"]) == normalize(r["label"]),
                         normalize(r["direct_prediction"]) == normalize(r["label"])) for r in rows]
            correct = sum(pred for pred, _ in statuses)
            initial = sum(raw for _, raw in statuses)
            rescued = statuses.count((True, False))
            harmed = statuses.count((False, True))
            assert correct == initial + rescued - harmed
            edits = sum(r[f"{mode}_edits"] for r in rows)
            chars = sum(len(normalize(r["label"])) for r in rows)
            stats.update({
                f"{mode}_correct": correct, f"{mode}_accuracy": correct / count,
                f"{mode}_corrected": rescued, f"{mode}_harmed": harmed,
                f"{mode}_harm_rate_among_direct_correct": harmed / initial if initial else "",
                f"{mode}_character_edits": edits, f"{mode}_reference_characters": chars,
                f"{mode}_corpus_cer": edits / chars,
            })
        report.append(stats)
    return report


def oracle(split, groups):
    rows = []
    for mode, normalize in MODES:
        edits = total_chars = correct = 0
        for group in groups.values():
            label = normalize(group["direct"]["label"])
            least = min(edit_distance(label, normalize(r["prediction"])) for r in group.values())
            correct += least == 0
            edits += least
            total_chars += len(label)
        rows.append({"split": split, "matching": mode, "images": len(groups),
                     "oracle_correct": correct, "oracle_character_edits": edits,
                     "reference_characters": total_chars})
    return rows


def complete_oracle(rows):
    for row in rows:
        row["oracle_accuracy"] = row["oracle_correct"] / row["images"]
        row["oracle_corpus_cer"] = row["oracle_character_edits"] / row["reference_characters"]
    return rows


def main():
    models = frozen_models()
    methods = read_csv(DATA / "validation_baselines.csv")
    assert {r["method"] for r in methods} == {"direct", "best_fixed", "confidence_rule"}
    groups, images, context = validation_inputs()
    chosen = outgoing_paths(groups, images, context, methods, models)
    measured = score_choices("validation", groups, chosen)
    validation = summarize(measured, pooled=False)
    for recorded in methods:
        row = next(r for r in validation if r["method"] == recorded["method"])
        for field in ("strict_correct", "casefold_correct", "strict_character_edits",
                      "casefold_character_edits", "total_operations"):
            assert row[field] == int(recorded[field]), (row["method"], field)
    freeze = json.loads((RESULTS / "freeze.json").read_text(encoding="utf-8-sig"))
    for checkpoint in freeze["checkpoints"]:
        row = next(r for r in validation if (r["method"], r["seed"]) ==
                   (checkpoint["variant"], checkpoint["seed"]))
        verify_validation(checkpoint, row)
    write_csv(RESULTS / "validation_policy_predictions.csv", measured)
    write_csv(RESULTS / "validation_policy_metrics.csv", validation)
    write_csv(RESULTS / "validation_policy_oracle.csv", complete_oracle(oracle("validation", groups)))

    recognizer = load_recognizer("cuda")
    with Image.open(DATA_DIR / "demo.png") as image:
        assert recognize_word(recognizer, image) == "available"
    official = json.loads((TEST / "sources.json").read_text(encoding="utf-8-sig"))["shards"]
    assert {s["split"]: s["samples"] for s in official} == {"easy": 1619, "medium": 1411, "hard": 1343}
    all_records, oracles = [], []
    for shard in official:
        split = shard["split"]
        groups, images, context = official_inputs(shard, recognizer)
        paths = outgoing_paths(groups, images, context, methods, models)
        all_records.extend(score_choices(split, groups, paths))
        oracles.extend(oracle(split, groups))
        print(f"{split}: all frozen methods scored on {len(groups)} words.", flush=True)
    for mode, _ in MODES:
        shards = [row for row in oracles if row["matching"] == mode]
        pooled = {field: sum(r[field] for r in shards) for field in (
            "images", "oracle_correct", "oracle_character_edits", "reference_characters")}
        oracles.append(dict(split="pooled", matching=mode, **pooled))
    assert len(all_records) == 4373 * 9
    write_csv(RESULTS / "test_predictions.csv", all_records)
    write_csv(RESULTS / "test_metrics.csv", summarize(all_records, pooled=True))
    write_csv(RESULTS / "test_oracle.csv", complete_oracle(oracles))
    run = {"freeze_sha256": digest(RESULTS / "freeze.json"),
           "baseline_settings_sha256": digest(DATA / "validation_baselines.csv"),
           "evaluator_sha256": digest(Path(__file__)), "test_shards": official,
           "method": "Policies choose from current image, confidence, step budget and history. "
                     "Identical cached OCR outcomes are scored for matching paths. "
                     "Reported average operations count chosen preprocessing steps; "
                     "the offline comparison also enumerates unused paths to compute the oracle."}
    (RESULTS / "evaluation_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"Saved {len(all_records)} test decisions and {len(measured)} validation decisions.", flush=True)


if __name__ == "__main__":
    main()
