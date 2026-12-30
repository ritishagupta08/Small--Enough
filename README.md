# Animal Anomaly Detection for an Offline Farm Camera

A compact CNN classifies familiar farm animals. High-confidence familiar predictions are
skipped; low-confidence predictions are treated as unfamiliar and trigger recording/alerting.

## Important dataset protocol

This repository does not contain or claim to contain a fabricated dataset. Before training,
collect at least 200 **distinct original images per familiar class**, then create fixed,
non-overlapping train/validation/test splits. Keep the reserved unfamiliar classes entirely
out of training, validation, architecture selection, and threshold tuning.

Suggested starting source: Animals-10 (Kaggle):
https://www.kaggle.com/datasets/alessiocorrado99/animals10

Animals-10 contains these labels: dog, cat, horse, spider, butterfly, chicken, sheep,
cow, squirrel, elephant. It is a useful source for some classes, but it does not provide
buffalo, goat, or pig. Add another documented dataset or collect those images yourself.
Do not assume a class has 200 distinct images until you inspect and deduplicate it.

Suggested familiar set (adapt to actual source availability):
cow, chicken, sheep, horse, dog, cat, elephant, goat, buffalo, pig.
Suggested held-out unfamiliar set: deer and bear. These classes must not be used to tune
the confidence threshold. Obtain them from a separately documented source.

## Folder layout

Put images into this structure. Use unique images in each split.

```text
dataset/
  train/
    cow/ chicken/ sheep/ horse/ dog/ cat/ elephant/ goat/ buffalo/ pig/
  val/
    cow/ chicken/ sheep/ horse/ dog/ cat/ elephant/ goat/ buffalo/ pig/
  test/
    cow/ chicken/ sheep/ horse/ dog/ cat/ elephant/ goat/ buffalo/ pig/
  unfamiliar_test/
    deer/ bear/
```

Each class directory contains image files. Use a fixed random seed and preserve a manifest
of filenames and source URLs. Keep unfamiliar_test sealed until all model and threshold
choices are frozen.

## Setup

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install torch torchvision pillow matplotlib scikit-learn pandas jupyter thop
```

## Train and evaluate

```bash
jupyter notebook notebook.ipynb
```

Run all cells in order. The notebook trains a basic CNN and an improved depthwise-separable
CNN on identical splits, plots training/validation curves, selects a threshold using only
validation data, and evaluates the reserved unfamiliar set once at the end.

## Run inference

```bash
python inference.py path/to/animal.jpg --weights best_model.pth
```

Output fields:
- `prediction`: familiar class name or `unfamiliar`
- `confidence`: maximum softmax probability
- `decision`: `skip` or `record_and_alert`
- `latency_ms`: measured single-image CPU latency

## Decision policy and caveat

The improved model uses a validation-selected maximum-softmax-probability threshold.
A score below the threshold is rejected as unfamiliar/uncertain. Softmax confidence is
not a calibrated probability and can be overconfident on out-of-distribution images.
Report false-record rate on familiar test images and missed-unfamiliar rate on the sealed
unfamiliar test images separately.

## Hardware budget

The notebook reports parameter count, raw state-dict file size, MACs, and CPU latency.
The final artifact is valid only if it meets <=1,000,000 parameters, <=5 MiB weights,
<=100 million MACs, and 128x128 input. Do not claim compliance until the measured values
are printed on the target CPU. Use `torch.save` without ZIP compression for the weights
size check if the submission interprets the 5 MiB limit as uncompressed storage.

## Results

Fill this table with measured values after running the notebook. Do not invent results.

| Metric | Basic CNN | Improved CNN |
|---|---:|---:|
| Test accuracy | TBD | TBD |
| Macro F1 | TBD | TBD |
| Parameters | TBD | TBD |
| Weight file size (MiB) | TBD | TBD |
| MACs/image | TBD | TBD |
| CPU ms/image | TBD | TBD |
| Familiar unnecessary-record rate | TBD | TBD |
| Unfamiliar miss rate | TBD | TBD |

## Reproducibility

The notebook fixes random seeds, uses the same split for both models, saves validation
curves and reports the exact threshold. Dataset manifests should include source, license,
download date, class, filename, and split.
