#!/usr/bin/env bash
# Reproduce every number and figure in the report (CPU only; ~3.5 h on a 4-core laptop).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p logs
$PY -u -m src.eda       | tee logs/eda.log        # dataset figures, class balance
$PY -u -m src.classical | tee logs/classical.log  # 16 handcrafted-feature models, 5-fold CV
$PY -u -m src.shift     | tee logs/shift.log      # adversarial validation (dataset shift)
$PY -u -m src.deep --config small_cnn resnet18_scratch resnet18_imagenet --seeds 0 1 2 | tee logs/deep_main.log
$PY -u -m src.deep --config abl_imagenet_noaug abl_imagenet_noweight --seeds 0 1 2 | tee logs/deep_ablation.log
$PY -u -m src.deep --config abl_imagenet_128px --seeds 0 | tee -a logs/deep_ablation.log   # 4x the compute: one seed
$PY -u -m src.gradcam   | tee logs/gradcam.log    # saliency maps, 64 px model (4x4 maps)
$PY -u -m src.gradcam --run abl_imagenet_128px_s0 --layer layer3 | tee -a logs/gradcam.log   # 128 px model (8x8)
$PY -u -m src.evaluate  | tee logs/evaluate.log   # tables, statistics, remaining figures
