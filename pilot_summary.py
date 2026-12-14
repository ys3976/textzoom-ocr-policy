"""Summarize paired OCR predictions from the TextZoom training-shard pilot."""

import csv
from itertools import permutations
from pathlib import Path


OPERATIONS = ("contrast", "denoise", "deskew")
SEQUENCES = ("direct", *OPERATIONS, *("+".join(pair) for pair in permutations(OPERATIONS, 2)))


def edit_distance(reference, prediction):
    """Unit-cost character insertions, deletions and substitutions."""
    previous = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(prediction, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (expected != actual),
            ))
        previous = current
    return previous[-1]


def _group_predictions(rows):
    grouped = {}
    labels = {}
    for row in rows:
        image_id, sequence = row["image_id"], row["sequence"]
        predictions = grouped.setdefault(image_id, {})
        if sequence in predictions:
            raise ValueError(f"Duplicate sequence {sequence!r} for image {image_id!r}")
        if labels.setdefault(image_id, row["label"]) != row["label"]:
            raise ValueError(f"Inconsistent labels for image {image_id!r}")
        if not isinstance(row["label"], str) or not isinstance(row["prediction"], str):
            raise ValueError(f"Expected a text label and prediction for image {image_id!r}")
        predictions[sequence] = row["prediction"]
    if not grouped:
        raise ValueError("No predictions to summarize")
    expected = set(SEQUENCES)
    for image_id, predictions in grouped.items():
        if set(predictions) != expected:
            raise ValueError(f"Unexpected or missing sequences for image {image_id!r}: "
                             f"{sorted(set(predictions) ^ expected)}")
    return grouped, labels


def _write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _paired_figure(metrics, destination):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    methods = [row for row in metrics if row["sequence"] != "direct"]
    names = {"contrast": "Contrast", "denoise": "Denoise", "deskew": "Deskew"}
    labels = [" → ".join(names[op] for op in row["sequence"].split("+")) for row in methods]
    helped = [row["casefold_corrected"] for row in methods]
    harmed = [row["casefold_harmed"] for row in methods]
    positions = list(range(len(methods)))
    peak = max(1, max(helped), max(harmed))
    limit = peak + max(2, peak * 0.25)

    figure = Figure(figsize=(8.4, 5.3), layout="constrained")
    axis = figure.subplots()
    figure.suptitle("Which preprocessing steps correct or introduce word errors?", fontsize=15, weight="bold")
    axis.set_title(
        f"TextZoom train1  ·  {metrics[0]['images']} paired images  ·  "
        "exact word, ignoring letter case",
        loc="left", size=10, pad=13,
    )
    axis.barh(positions, [-n for n in harmed], height=0.56, color="#a44e29",
              label="Correct → wrong", zorder=2)
    axis.barh(positions, helped, height=0.56, color="#18766d",
              label="Wrong → correct", zorder=2)
    for y, (loss, gain) in enumerate(zip(harmed, helped)):
        axis.text(-loss - limit * 0.022, y, str(loss), ha="right", va="center", size=9)
        axis.text(gain + limit * 0.022, y, str(gain), ha="left", va="center", size=9)
    axis.set_yticks(positions, labels=labels)
    axis.invert_yaxis()
    axis.set_xlim(-limit, limit)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{abs(x):g}"))
    axis.axvline(0, color="#555555", linewidth=0.9)
    axis.xaxis.grid(True, color="#e2e5e5", linewidth=0.7)
    axis.set_xlabel("Number of images changed relative to direct OCR")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0, pad=8)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False)
    figure.savefig(destination, dpi=170)


def write_summary(rows, output_dir):
    """Write fixed-method CSV, label-informed ceiling CSV and paired-change figure.

    CER is total Levenshtein edits / total reference characters, including
    punctuation. Casefold changes only letter case. The oracle uses labels to
    choose the best of all ten outputs for each image.
    """
    grouped, labels = _group_predictions(rows)
    count = len(grouped)
    metrics = [{"sequence": seq, "images": count} for seq in SEQUENCES]
    oracle = []

    for mode, normalize in (("strict", str), ("casefold", str.casefold)):
        references = {i: normalize(label) for i, label in labels.items()}
        total_chars = sum(len(word) for word in references.values())
        if total_chars == 0:
            raise ValueError("Cannot compute corpus CER with zero reference characters")
        direct_ids = {i for i, predictions in grouped.items()
                      if normalize(predictions["direct"]) == references[i]}
        any_correct = set()
        for record in metrics:
            sequence = record["sequence"]
            correct_ids = set()
            edits = 0
            for image_id, predictions in grouped.items():
                reference = references[image_id]
                hypothesis = normalize(predictions[sequence])
                if reference == hypothesis:
                    correct_ids.add(image_id)
                else:
                    edits += edit_distance(reference, hypothesis)
            any_correct.update(correct_ids)
            record.update({
                f"{mode}_correct": len(correct_ids),
                f"{mode}_accuracy": round(len(correct_ids) / count, 6),
                f"{mode}_corrected": len(correct_ids - direct_ids),
                f"{mode}_harmed": len(direct_ids - correct_ids),
                f"{mode}_character_edits": edits,
                f"{mode}_reference_characters": total_chars,
                f"{mode}_corpus_cer": round(edits / total_chars, 6),
            })
        gain = len(any_correct) - len(direct_ids)
        oracle.append({
            "matching": mode,
            "images": count,
            "direct_correct": len(direct_ids),
            "any_sequence_correct": len(any_correct),
            "additional_words": gain,
            "direct_accuracy": round(len(direct_ids) / count, 6),
            "oracle_accuracy": round(len(any_correct) / count, 6),
            "gain_percentage_points": round(100 * gain / count, 6),
        })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "pilot_metrics.csv", metrics)
    _write_csv(output_dir / "pilot_oracle.csv", oracle)
    _paired_figure(metrics, output_dir / "pilot_paired_changes.png")
    return metrics, oracle
