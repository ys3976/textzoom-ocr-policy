# When does image enhancement help text recognition?

Can a small neural network decide when a blurry word needs preprocessing? On each crop, the network can stop, enhance contrast, reduce noise or correct a small tilt. The OCR reader stays frozen. The decision network gets up to two different operations and reads the result after each one.

The experiment compares two readers on [TextZoom](https://github.com/WenjiaWang0312/TextZoom). For each reader, it trains a visual policy and a control that sees confidence and action history without the image. **On 4,373 official words, the primary PARSeq policy recovered two extra words. A simple confidence rule recovered the same net count.** The advantage over direct reading disappeared in a separate check on 2,294 words.

## First, unpack the project modules

Download or clone this repository. If you used GitHub’s **Download ZIP**, extract that outer archive first. Open a terminal in the folder containing this README. Use Python 3.11 for the following one-time setup before running any demo, test or training command.

```sh
python -m zipfile -e submodules-and-weights.zip .
python -m unittest -v test_project
```

On Windows, you can use `py -3.11` in place of `python`. Both commands use only the standard library. The [included archive](submodules-and-weights.zip) restores the five folders `backbone_study`, `data`, `policy_results`, `deep_study` and `vendor`. These contain the nested source files, reader licenses, configuration and twelve policy checkpoints. The raw datasets and pretrained readers are fetched separately. All six tests should pass before you continue.

## Run the end-to-end demo

Use **64-bit Python 3.11** from the directory containing this README. The example runs on CPU or CUDA. The repository includes the small trained policies. The demo downloads the frozen PARSeq weights and one TextZoom shard, about 101 MB total.

Create an environment in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux, use `python3.11 -m venv .venv` followed by `source .venv/bin/activate`. If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` in place of `python` below.

For the CPU demo, install the PyTorch CPU wheels.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
```

For full training or a CUDA demo, choose the CUDA 12.6 wheels instead.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 torchvision==0.22.1
```

Then run the demo.

```sh
python -m pip install -r requirements.txt
python fetch_assets.py --group demo
python run_demo.py --output demo_run
```

The script reads TextZoom medium **#642**. The recorded run produced the following trace on both CPU and CUDA.

```text
Input crop: 48 x 29 pixels
Read 1: 'Putore', confidence 0.682109, action deskew
Read 2: 'have', confidence 0.992652, action stop
Output: 'have'
Reference: 'have', exact match: True
```

Inspect `demo_run/input.png`, `demo_run/step_1_deskew.png` and `demo_run/trace.json`. The policy sees the current crop, the reader’s confidence, remaining steps and which operations it has used. The script retrieves the reference only after the last prediction. This example was chosen to illustrate a correction. The benchmark scores below cover all official words.

- Try another medium image with `python run_demo.py --id 100 --output demo_run/word100`. IDs run from 1 to 1,411. Use `--device cpu` to force CPU inference.
- For a word you cropped yourself, use `python -m deep_study.recognize path/to/word.png`. Only the PARSeq weights are needed. Fetch them separately with `python fetch_assets.py --group parseq`.
- For the original CRNN pipeline on CUDA, run `python fetch_assets.py --group ocr`, then `python recognize_word.py vendor/crnn/data/demo.png`.

## Results

Strict exact-word matching preserves case, spaces and punctuation. Corpus character error rate (CER) divides total edit distance by total reference characters. The visual rows use the prespecified primary seed 17.

| Reader | Input policy | Correct words | Exact accuracy | CER | Operations per word |
|---|---|---:|---:|---:|---:|
| CRNN | Direct | 377 | 8.62% | 75.35% | 0.000 |
| CRNN | Visual CNN | 395 | 9.03% | 75.64% | 1.405 |
| PARSeq | Direct | 3,254 | 74.41% | 17.59% | 0.000 |
| PARSeq | Always try deskew | 3,260 | 74.55% | 17.47% | 1.000 |
| PARSeq | Deskew below 0.90 confidence | 3,256 | 74.46% | 17.52% | 0.213 |
| PARSeq | Context only | 3,254 | 74.41% | 17.59% | 0.000 |
| PARSeq | Visual CNN | 3,256 | 74.46% | 17.50% | 0.146 |

The direct readers differ in alphabet, pretraining, color input and decoding. Within PARSeq, the visual policy gained 2, 3 and 0 words for seeds 17, 29 and 43. Its primary run only selected stop or deskew. Of 1,119 direct mistakes, an answer-aware search found 87 with a correct path. Only 15 were recoverable by deskew alone. Operations count selected processing steps, including deskew attempts that leave the input intact. Runtime depends on hardware and OCR calls.

The follow-up reused an already examined test benchmark. In a separate check, the models were locked before scoring the remaining 2,294 words from the second training shard. Direct PARSeq and the primary CNN each read 1,923 correctly. The CNN saved one edit in 10,780 reference characters. The check excludes exact pixel duplicates with earlier cohorts, although related scenes may remain.

## Reproduce the study

### Offline checks

These six tests need only Python 3.11. They check edit distance, synthetic action targets, asset manifests, checkpoint hashes, baseline regeneration and separation of the two run modes.

```sh
python -m unittest -v test_project
```

### Full experiment

The original runs used Windows x64, Python 3.11.14, PyTorch 2.7.1 with CUDA 12.6 and an NVIDIA RTX 3070 Ti Laptop GPU (8 GiB). Use a compatible NVIDIA GPU for this section. Run from the repository root. The downloader verifies file sizes and SHA-256 digests against [assets.json](assets.json). If an upstream download fails, save the file from its author link to the listed path and rerun verification.

```sh
python fetch_assets.py
python fetch_assets.py --verify-only
```

Choose a new directory outside the checkout for each run. Each command works in an isolated copy and leaves the checkout intact. Add `--stage-only` to verify and copy the inputs, then list the individual commands without running them.

```sh
python reproduce.py replay --output ../textzoom-replay
python reproduce.py train --output ../textzoom-training
```

**Replay** loads the twelve recorded policy checkpoints. It reconstructs the training states and OCR measurements, checks that inputs agree with the recorded manifests, scores the official benchmark, repeats the locked follow-up and runs the paired analyses. Serialized caches and OCR outputs can vary across GPUs or library versions. Replay stops on a mismatch. Use the training workflow for a new run with its own manifests.

**Train** fits twelve new policies using the same split and validation procedure, then scores them and runs the paired analyses. The original 2,294-word check is tied to the original frozen checkpoints and is excluded from this mode. In both modes, generated per-image predictions, reference words, caches and sample figures remain local to the output directory.

### How the code fits together

1. [Training split](prepare_textzoom.py) selects 3,000 images for training and 500 for validation from `train1`. The holdout script (`backbone_study/prepare_holdout.py`) selects 500 images from `train2` for the earlier reader comparison. The official easy, medium and hard sets total 4,373 crops.
2. [Target construction](textzoom_targets.py) scores all ten admissible paths on training crops. Each action receives the lowest attainable normalized edit distance plus 0.05 per future operation, assuming the best continuation. An oracle can use the answer for scoring. The live policy never receives it.
3. [The network](textzoom_policy.py) estimates the cost of stopping and the extra cost of each legal action. [Training](train_policy.py) fits the CRNN policies. The PARSeq fit (`deep_study/fit.py`) uses the same optimizer and loss with its own reader’s errors.
4. [CRNN evaluation](evaluate_policy.py) and PARSeq evaluation (`deep_study/evaluate.py`) score policies on the same word IDs. Paired analysis (`deep_study/analyze.py`) resamples words within difficulty 10,000 times. The control (`deep_study/path_control.py`) randomly reassigns complete paths 5,000 times per visual model while preserving action counts within difficulty.

## Credits and scope

The student supplied the proposal, research question and action-cost design. Project work covers the split, preprocessing policies, reader adapters, training, matched evaluation, statistical controls and demo. OpenAI Codex assisted with implementation, execution, checks, analysis and drafting.

- Wang et al. provide [TextZoom](https://github.com/WenjiaWang0312/TextZoom) and its [annotations and task design](https://arxiv.org/abs/2005.03341).
- Shi et al. describe [CRNN](https://arxiv.org/abs/1507.05717). The included [PyTorch implementation](https://github.com/meijieru/crnn.pytorch/tree/3cc7904c5ba20b18fcdc2d02ac2b24a9be9eafaf) carries its MIT license (`vendor/crnn/LICENSE.md`). The local adapter checks the file hash before loading the legacy weight format.
- Bautista and Atienza describe [PARSeq](https://arxiv.org/abs/2207.06966). The included [inference sources](https://github.com/baudm/parseq/tree/1902db043c029a7e03a3818c616c06600af574be) retain the Apache 2.0 license (`backbone_study/vendor/parseq/LICENSE`) and NOTICE (`backbone_study/vendor/parseq/NOTICE`). The authors supply the [reader weights](https://github.com/baudm/parseq/releases/tag/v1.0.0).
- OpenCV supplies the contrast, bilateral filtering and rotation primitives. The proposal drew inspiration from [AgenticIR](https://arxiv.org/abs/2410.17809).

This repository includes twelve project-trained policy checkpoints. The model manifests contain hashes used to verify replay, including validation totals regenerated locally. Obtain the raw data and pretrained recognizer weights from their respective providers under the applicable terms.
