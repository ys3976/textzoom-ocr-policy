"""Run the frozen visual policy on one cropped word, using only the selected operations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pack_policy_data import ACTIONS, STATES
from run_textzoom_pilot import OPERATIONS, RESIZE, read_variants
from textzoom_policy import load_policy
from vendor.crnn.local_demo import load_recognizer

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def recognize_crop(image, recognizer, policy):
    gray = np.asarray(image.convert("RGB").convert("L"))
    used = []
    trace = []
    for remaining in (2, 1, 0):
        _, word, confidence = next(read_variants(recognizer, {"current": gray}))
        step = {"prediction": word, "confidence": round(confidence, 8)}
        trace.append(step)
        if remaining == 0:
            step["decision"] = "budget_exhausted"
            break
        aux = [confidence, remaining, *(float(a in used) for a in STATES[1:])]
        context = torch.tensor([aux], device="cuda", dtype=torch.float32)
        pixels = RESIZE(Image.fromarray(gray)).unsqueeze(0).to("cuda")
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            scores = policy(pixels, context)[0]
        allowed = torch.tensor([action not in used for action in ACTIONS], device="cuda")
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite policy output")
        action = ACTIONS[int(scores.masked_fill(~allowed, torch.inf).argmin())]
        step["decision"] = action
        if action == "stop":
            break
        used.append(action)
        gray = OPERATIONS[action](gray)
    return {"word": word, "operations": used, "trace": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to an image containing one cropped word")
    args = parser.parse_args()
    recognizer = load_recognizer("cuda")
    policy = load_policy(ROOT / "policy_results/checkpoints/visual_17.pt", "cuda")
    with Image.open(args.image) as crop:
        result = recognize_crop(crop, recognizer, policy)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
