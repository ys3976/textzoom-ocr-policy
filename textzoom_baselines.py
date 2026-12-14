"""Fit OCR preprocessing rules on training observations, then score held-out images."""

import csv
import math
from pathlib import Path

from pilot_summary import OPERATIONS, SEQUENCES


# The last threshold also selects images whose rounded confidence equals 1.
THRESHOLDS = tuple(i / 20 for i in range(21)) + (math.nextafter(1.0, 2.0),)
STEP_COUNTS = {s: 0 if s == "direct" else 1 + s.count("+") for s in SEQUENCES}


def _group(rows):
    groups = {}
    for row in rows:
        image_id = int(row["image_id"])
        sequence = row["sequence"]
        group = groups.setdefault(image_id, {})
        if sequence in group:
            raise ValueError(f"Repeated sequence {sequence} on image {image_id}")
        group[sequence] = row
    if not groups:
        raise ValueError("Each split must have at least one image")
    for image_id, group in groups.items():
        if set(group) != set(SEQUENCES) or len({r["label"] for r in group.values()}) != 1:
            raise ValueError(f"Missing sequences or inconsistent labels on image {image_id}")
        if not 0 <= float(group["direct"]["confidence"]) <= 1:
            raise ValueError(f"Invalid direct OCR confidence on image {image_id}")
    return groups


def _pick(group, sequence, threshold):
    if threshold is None or float(group["direct"]["confidence"]) < threshold:
        return group[sequence]
    return group["direct"]


def _fit_score(training, sequence, threshold):
    # All candidates have the same training reference texts and denominators.
    edits = 0
    correct = 0
    operations = 0
    for group in training.values():
        row = _pick(group, sequence, threshold)
        edits += int(row["strict_edits"])
        correct += row["prediction"] == row["label"]
        operations += STEP_COUNTS[row["sequence"]]
    return edits, -correct, operations


def _evaluate(validation, method, sequence, threshold):
    selections = []
    for image_id, group in validation.items():
        row = _pick(group, sequence, threshold)
        selections.append({
            "image_id": image_id, "method": method, "sequence": row["sequence"],
            "operations": STEP_COUNTS[row["sequence"]], "label": row["label"],
            "direct_prediction": group["direct"]["prediction"],
            "direct_confidence": group["direct"]["confidence"],
            "prediction": row["prediction"], "strict_edits": int(row["strict_edits"]),
            "casefold_edits": int(row["casefold_edits"]),
        })
    count = len(selections)
    operations = sum(s["operations"] for s in selections)
    metrics = {
        "method": method, "fitted_sequence": sequence,
        "threshold_below": threshold if threshold is not None else "",
        "images": count, "total_operations": operations,
        "average_operations": operations / count,
    }
    for mode, normalize in (("strict", str), ("casefold", str.casefold)):
        edits = sum(s[f"{mode}_edits"] for s in selections)
        chars = sum(len(normalize(s["label"])) for s in selections)
        if chars == 0:
            raise ValueError("Corpus CER requires a non-empty reference corpus")
        correct = corrected = harmed = direct_correct = 0
        for selected in selections:
            label = normalize(selected["label"])
            was_correct = normalize(selected["direct_prediction"]) == label
            is_correct = normalize(selected["prediction"]) == label
            correct += is_correct
            direct_correct += was_correct
            corrected += is_correct and not was_correct
            harmed += was_correct and not is_correct
        metrics.update({
            f"{mode}_correct": correct, f"{mode}_accuracy": correct / count,
            f"{mode}_corrected": corrected, f"{mode}_harmed": harmed,
            f"{mode}_harm_rate_among_direct_correct": harmed / direct_correct if direct_correct else "",
            f"{mode}_character_edits": edits, f"{mode}_reference_characters": chars,
            f"{mode}_corpus_cer": edits / chars,
        })
    return metrics, selections


def write_baselines(train_rows, validation_rows, out_dir):
    """Fit on training only. Return and save one held-out summary per method.

    Select by lowest strict corpus CER, then most strictly correct words, then
    fewest preprocessing operations. Remaining ties use the sequence order in
    SEQUENCES and lowest threshold. Casefold changes only case.
    """
    training = _group(train_rows)
    fixed = min(SEQUENCES, key=lambda seq: _fit_score(training, seq, None))
    rules = ((op, threshold) for op in OPERATIONS for threshold in THRESHOLDS)
    op, threshold = min(rules, key=lambda rule: _fit_score(training, *rule))

    validation = _group(validation_rows)
    if training.keys() & validation.keys():
        raise ValueError("Training and validation image IDs overlap")
    settings = (("direct", "direct", None), ("best_fixed", fixed, None),
                ("confidence_rule", op, threshold))
    metrics = []
    predictions = []
    for method, sequence, cutoff in settings:
        summary, rows = _evaluate(validation, method, sequence, cutoff)
        metrics.append(summary)
        predictions.extend(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("validation_baselines.csv", metrics),
                          ("validation_baseline_predictions.csv", predictions)):
        with (out_dir / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return metrics
