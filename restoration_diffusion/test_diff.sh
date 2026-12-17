#!/bin/bash
. /root/venv_diff/bin/activate
F=/root/venv_diff/lib/python3.12/site-packages/basicsr/data/degradations.py; pip install -q pandas
sed -i 's/from torchvision.transforms.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/' $F
python -c "import torch,basicsr;print('torch',torch.__version__,'basicsr ok')"
mkdir -p /root/rtest/in && cp /root/rin/scface/0000[0-3].png /root/rtest/in/
cd /root/tools/DiffBIR
export HF_HOME=/root/hf
time python -u inference.py --task face --upscale 1 --version v2.1 --captioner none --cfg_scale 8 --noise_aug 0 --input /root/rtest/in --output /root/rtest/diffbir 2>&1 | tail -15
ls /root/rtest/diffbir
