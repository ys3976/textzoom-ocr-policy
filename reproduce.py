"""Replay frozen models or retrain both policies in a new, isolated run directory."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import fetch_assets

ROOT = Path(__file__).resolve().parent
SOURCES = """
assets.json fetch_assets.py requirements.txt data/textzoom/test/sources.json
run_textzoom_pilot.py pilot_transforms.py pilot_summary.py prepare_textzoom.py
textzoom_targets.py textzoom_baselines.py textzoom_policy.py pack_policy_data.py
train_policy.py evaluate_policy.py recognize_word.py
backbone_study/protocol.json
backbone_study/fetch_parseq.py backbone_study/parseq_adapter.py
backbone_study/prepare_holdout.py backbone_study/run_comparison.py
backbone_study/summarize_comparison.py
deep_study/measure.py deep_study/fit.py deep_study/evaluate.py deep_study/replay_baselines.py
deep_study/recognize.py deep_study/verify_online.py deep_study/analyze.py
deep_study/path_control.py deep_study/unseen.py deep_study/check_unseen.py
""".split()
REPLAY = """
policy_results/freeze.json deep_study/results/freeze.json
deep_study/locked_check.json
""".split()


def steps(mode):
    yield ("run_textzoom_pilot.py",)
    yield ("prepare_textzoom.py",)
    yield ("pack_policy_data.py",)
    if mode == "train":
        yield ("train_policy.py",)
    yield ("evaluate_policy.py",)
    yield ("-m", "backbone_study.prepare_holdout")
    yield ("-m", "backbone_study.run_comparison")
    yield ("-m", "deep_study.measure")
    if mode == "train":
        yield ("-m", "deep_study.fit")
    else:
        yield ("-m", "deep_study.replay_baselines")
    yield ("-m", "deep_study.evaluate")
    if mode == "replay":
        yield ("-m", "deep_study.unseen")
        yield ("-m", "deep_study.check_unseen")
    yield ("-m", "deep_study.verify_online")
    yield ("-m", "deep_study.analyze")
    yield ("-m", "deep_study.path_control", "--rebuild")


def inputs(mode):
    files = set(SOURCES)
    for folder in ("vendor/crnn", "backbone_study/vendor/parseq"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and (path.suffix in (".py", ".yaml", ".md") or path.name in {"NOTICE", "LICENSE"}):
                files.add(path.relative_to(ROOT).as_posix())
    for item in json.loads((ROOT / "assets.json").read_bytes()):
        fetch_assets.restore(ROOT, item, verify_only=True)
        files.add(item["path"])
    if mode == "replay":
        files.update(REPLAY)
        for manifest in ("policy_results/freeze.json", "deep_study/results/freeze.json"):
            for entry in json.loads((ROOT / manifest).read_bytes())["checkpoints"]:
                path = (ROOT / entry["path"]).resolve()
                if not path.is_relative_to(ROOT) or fetch_assets.sha256(path) != entry["sha256"]:
                    raise ValueError(f"Unexpected checkpoint in {manifest}")
                files.add(entry["path"])
    return sorted(files)


def stage(destination, mode):
    if destination.is_relative_to(ROOT) or destination.exists():
        raise FileExistsError("Use a new folder outside this checkout.")
    source_files = inputs(mode)
    destination.mkdir(parents=True)
    for rel in source_files:
        target = (destination / rel).resolve()
        source = (ROOT / rel).resolve()
        if not source.is_relative_to(ROOT) or not target.is_relative_to(destination):
            raise ValueError(f"Invalid path: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "train"))
    parser.add_argument("--output", required=True, type=Path, help="New directory outside this checkout")
    parser.add_argument("--stage-only", action="store_true", help="Verify and copy inputs, then list commands")
    args = parser.parse_args()
    if not args.stage_only:
        import torch
        if not torch.cuda.is_available():
            parser.error("Full experiments require CUDA. For CPU inference, use python run_demo.py.")
    run_dir = args.output.resolve()
    stage(run_dir, args.mode)
    print(f"Run folder: {run_dir}", flush=True)
    for step in steps(args.mode):
        print("python", *step, flush=True)
        if not args.stage_only:
            subprocess.run([sys.executable, "-B", "-u", *step], cwd=run_dir, check=True)


if __name__ == "__main__":
    main()
