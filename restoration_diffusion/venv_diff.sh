#!/bin/bash
set -e
python3 -m venv --system-site-packages /root/venv_diff
. /root/venv_diff/bin/activate
python -c "import torch,torchvision;print(torch.__version__,torchvision.__version__)"
pip install -q "omegaconf" "accelerate" "einops" "timm" "pytorch-lightning" "lpips" "facexlib" "polars" "torchsde" "transformers==4.37.2" "sentencepiece" "fairscale" "ftfy" "regex" "scipy" "opencv-python-headless" "kornia" "scikit-image" "loguru" "gdown" "basicsr" "open_clip_torch" 2>&1 | tail -5
python - <<'P'
import importlib
for m in ["omegaconf","accelerate","einops","timm","pytorch_lightning","lpips","facexlib","torchsde","transformers","open_clip","basicsr","kornia"]:
    try: importlib.import_module(m); print("ok",m)
    except Exception as e: print("FAIL",m,e)
P
