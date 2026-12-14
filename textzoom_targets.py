"""Offline, label-informed action-cost targets for the two-step TextZoom experiment."""

import csv
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

from pilot_summary import OPERATIONS, SEQUENCES, edit_distance


FIELDS = (
    "split", "image_id", "state", "remaining_steps", "action", "target_cost",
    "best_terminal_sequence", "additional_steps", "is_best_action",
)


def _decision_rows(split, image_id, word_length, edits, penalty):
    """Count only operations still to be performed from the specified state."""
    terminal_cer = {name: Fraction(value, word_length) for name, value in edits.items()}
    for state in ("direct", *OPERATIONS):
        root = state == "direct"
        remaining_steps = 2 if root else 1
        options = {"stop": (terminal_cer[state], 0, state)}
        for action in OPERATIONS:
            if action == state:
                continue
            next_state = action if root else f"{state}+{action}"
            reachable = [(terminal_cer[next_state] + penalty, 1, next_state)]
            if root:
                for second in OPERATIONS:
                    if second != action:
                        terminal = f"{action}+{second}"
                        reachable.append((terminal_cer[terminal] + 2 * penalty, 2, terminal))
            # Stable min uses the declared operation order when cost and length tie.
            options[action] = min(reachable, key=lambda candidate: candidate[:2])
        best_action = min(options, key=lambda action: options[action][:2])
        for action, (cost, extra_steps, terminal) in options.items():
            yield (
                split, image_id, state, remaining_steps, action, format(float(cost), ".12g"),
                terminal, extra_steps, int(action == best_action),
            )


def write_action_targets(rows, output_path, penalty=0.05):
    """Write 13 legal state/action costs per image and return the row count.

    Each cost is the lowest attainable strict word-level CER plus a fixed
    penalty per additional operation. STOP incurs no processing cost. These
    targets use true transcriptions and are only for supervision or evaluation.
    """
    penalty = Fraction(str(penalty))
    if penalty < 0:
        raise ValueError("The operation penalty must be nonnegative")
    grouped = {}
    owners = {}
    for row in rows:
        split, image_id = row["split"], int(row["image_id"])
        sequence, label = row["sequence"], row["label"]
        if split not in ("train", "validation") or image_id < 1:
            raise ValueError(f"Invalid split or image ID: {(split, image_id)}")
        if owners.setdefault(image_id, split) != split:
            raise ValueError(f"Image {image_id} appears in multiple splits")
        if sequence not in SEQUENCES or not isinstance(label, str) or not label:
            raise ValueError(f"Invalid sequence or label for image {image_id}: {sequence!r}")
        reference, edits = grouped.setdefault((split, image_id), (label, {}))
        if reference != label or sequence in edits:
            raise ValueError(f"Conflicting label or duplicate sequence for {image_id}: {sequence!r}")
        distance = edit_distance(label, row["prediction"])
        if str(distance) != str(row["strict_edits"]):
            raise ValueError(f"Wrong strict edit count for {image_id}: {sequence!r}")
        edits[sequence] = distance
    if not grouped:
        raise ValueError("No OCR rows supplied")
    for key, (_, edits) in grouped.items():
        if set(edits) != set(SEQUENCES):
            raise ValueError(f"Missing OCR sequences for {key}: {sorted(set(SEQUENCES) - edits.keys())}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with NamedTemporaryFile(
        "w", dir=output_path.parent, suffix=".csv", prefix=".targets-",
        encoding="utf-8", newline="", delete=False,
    ) as temp:
        temporary_path = Path(temp.name)
    try:
        with temporary_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(FIELDS)
            for (split, image_id), (label, edits) in sorted(grouped.items()):
                for target in _decision_rows(split, image_id, len(label), edits, penalty):
                    writer.writerow(target)
                    count += 1
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return count
