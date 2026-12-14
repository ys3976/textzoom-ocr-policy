"""Fit six cost policies on train1; select checkpoints and discounts on validation."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pack_policy_data import ACTIONS, STATES
from textzoom_policy import CostPolicy, load_policy

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "training_data"
OUT = ROOT / "policy_results"
SEEDS = (17, 29, 43)
VARIANTS = ("visual", "context")
DISCOUNTS = (0.0, 0.025, 0.05)
EPOCHS = 8
BATCH = 128


def load_split(split):
    with np.load(DATA / f"{split}_states.npz", allow_pickle=False) as arrays:
        ids = arrays["image_ids"]
        states = arrays["state_ids"]
        assert np.array_equal(ids, np.repeat(ids[::4], 4))
        assert np.array_equal(states, np.tile(np.arange(4), len(ids) // 4))
        values = {name: torch.from_numpy(arrays[name]).to("cuda")
                  for name in ("images", "context", "costs", "legal")}
    values["images"] = values["images"].float().div_(127.5).sub_(1)
    return values, ids[::4]


def loss_parts(output, costs, legal):
    predicted_diff = output[:, 1:] - output[:, :1]
    target_diff = costs[:, 1:] - costs[:, :1]
    mask = legal[:, 1:]
    difference_mse = ((predicted_diff - target_diff).square() * mask).sum() / mask.sum()
    stop_huber = F.smooth_l1_loss(output[:, 0], costs[:, 0], beta=0.2)
    return difference_mse, stop_huber


@torch.inference_mode()
def predict(model, data):
    model.eval()
    return torch.cat([model(image_batch, features) for image_batch, features in zip(
        data["images"].split(BATCH), data["context"].split(BATCH))])


def read_ocr(split):
    groups = {}
    with (DATA / f"{split}_ocr.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups.setdefault(int(row["image_id"]), {})[row["sequence"]] = row
    return groups


def rollout(scores, valid, image_ids, ocr):
    """Decide using scores/history only; look up the label only after stopping."""
    action_ids = scores.masked_fill(~valid, float("inf")).argmin(1).reshape(-1, 4).cpu().tolist()
    strict_edits = strict_correct = operations = total_chars = 0
    for image_id, actions in zip(image_ids, action_ids):
        first = actions[0]
        seq = STATES[first]
        if first:
            operations += 1
            second = actions[first]
            if second:
                assert first != second
                seq += "+" + ACTIONS[second]
                operations += 1
        row = ocr[image_id][seq]
        strict_edits += int(row["strict_edits"])
        strict_correct += int(row["strict_match"])
        total_chars += len(row["label"])
    return strict_edits, strict_correct, operations, total_chars


def fit(variant, seed, train, validation, val_ids, ocr):
    torch.manual_seed(seed)
    model = CostPolicy(variant).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001, foreach=False)
    count = len(train["costs"])
    best_mse = float("inf")
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = torch.zeros((), device="cuda")
        for ids in torch.randperm(count, device="cuda").split(BATCH):
            output = model(train["images"][ids], train["context"][ids])
            delta_mse, stop_huber = loss_parts(output, train["costs"][ids], train["legal"][ids])
            loss = delta_mse + 0.10 * stop_huber
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(ids)
        output = predict(model, validation)
        val_delta, val_stop = loss_parts(output, validation["costs"], validation["legal"])
        val_mse = val_delta.item()
        if not np.isfinite(val_mse) or not torch.isfinite(total_loss):
            raise FloatingPointError(f"Nonfinite training result for {variant}/{seed}, epoch {epoch}")
        history.append({
            "variant": variant, "seed": seed, "epoch": epoch,
            "training_loss": total_loss.item() / count,
            "validation_delta_mse": val_mse, "validation_stop_huber": val_stop.item(),
        })
        if val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"{variant}/{seed} epoch {epoch}: validation delta MSE {val_mse:.6f}", flush=True)
    model.load_state_dict(best_weights)
    scores = predict(model, validation)
    candidates = []
    for discount in DISCOUNTS:
        adjusted = scores.clone()
        adjusted[:, 1:] -= discount
        edits, correct, operations, chars = rollout(adjusted, validation["legal"], val_ids, ocr)
        candidates.append((edits, -correct, operations, discount, chars))
    edits, neg_correct, operations, discount, chars = min(candidates)
    model.nonstop_cost_discount.fill_(discount)
    path = OUT / "checkpoints" / f"{variant}_{seed}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save({"variant": variant, "seed": seed, "epoch": best_epoch, "model": model.state_dict()}, temporary)
    temporary.replace(path)
    restored = load_policy(path, "cuda")
    verified = rollout(predict(restored, validation), validation["legal"], val_ids, ocr)
    if verified != (edits, -neg_correct, operations, chars):
        raise RuntimeError(f"Validation rollout changed after saving {path}: {verified}")
    record = {
        "variant": variant, "seed": seed, "epoch": best_epoch,
        "path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "nonstop_cost_discount": discount, "validation_delta_mse": best_mse,
        "validation_images": len(val_ids), "strict_edits": edits, "strict_cer": edits/chars,
        "strict_correct": -neg_correct, "strict_accuracy": -neg_correct/len(val_ids),
        "total_operations": operations, "avg_operations": operations/len(val_ids),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    print(f"Selected {variant}/{seed} epoch {best_epoch}, discount {discount}, "
          f"CER {edits/chars:.4f}, ops/image {operations/len(val_ids):.3f}", flush=True)
    return record, history


def write_csv(filename, rows):
    with (OUT / filename).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train, train_ids = load_split("train")
    validation, val_ids = load_split("validation")
    assert len(train_ids) == 3000 and len(val_ids) == 500 and not set(train_ids) & set(val_ids)
    ocr = read_ocr("validation")
    assert set(ocr) == set(val_ids)
    all_history, records = [], []
    for seed in SEEDS:
        for variant in VARIANTS:
            selected, history = fit(variant, seed, train, validation, val_ids, ocr)
            records.append(selected)
            all_history.extend(history)
            write_csv("training_history.csv", all_history)
            write_csv("training_selected.csv", records)
    freeze = {
        "primary_seed": SEEDS[0], "seeds": SEEDS, "variants": VARIANTS, "checkpoints": records,
        "actions": ACTIONS, "states": STATES, "epochs": EPOCHS, "batch_size": BATCH,
        "optimizer": "AdamW, lr=0.001, weight_decay=0.001",
        "training_loss": "legal non-STOP relative-cost MSE plus 0.10 times STOP Huber (beta=0.2)",
        "epoch_selection": "lowest validation relative-cost MSE; earliest epoch on ties",
        "calibration": "subtract a validation-selected discount from each non-STOP cost at inference; minimize strict validation CER, then maximize strict accuracy, then fewest operations, then smallest discount",
        "discount_grid": DISCOUNTS, "target_penalty_per_operation": 0.05,
        "gpu": torch.cuda.get_device_name(), "torch_version": str(torch.__version__),
    }
    temporary = OUT / "freeze.tmp"
    temporary.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    temporary.replace(OUT / "freeze.json")
    print("Frozen all six checkpoints.", flush=True)


if __name__ == "__main__":
    main()
