#!/bin/bash
# TinyFace images live on the container disk (unzipped from the volume); then restore them after the main queue
mkdir -p /root/data/TinyFace && cd /root/data/TinyFace && unzip -q -o /workspace/lqfr_research/datasets/TinyFace/tinyface.zip "tinyface/Testing_Set/Probe/*"
ls /root/data/TinyFace/tinyface/Testing_Set/Probe | wc -l
while pgrep -f "run_diff.s[h]" >/dev/null; do sleep 60; done
export HF_HOME=/root/hf OMP_NUM_THREADS=16
CODE=/workspace/lqfr_research/code
rm -rf /root/rin/tinyface /root/rout/diffbir_tinyface /root/rout/difface_tinyface
cd $CODE && /workspace/lqfr_research/venv/bin/python -m src.restore_tinyface --method dump --dir /root/rin/tinyface
echo "=== DiffBIR tinyface $(date)"
cd /root/tools/DiffBIR && /root/venv_diff/bin/python -u inference.py --task face --upscale 1 --version v2.1 --captioner none --cfg_scale 8 --noise_aug 0 --input /root/rin/tinyface --output /root/rout/diffbir_tinyface > /root/log_diffbir_tinyface.txt 2>&1
cd $CODE && /workspace/lqfr_research/venv/bin/python -m src.restore_tinyface --method fromdir --tag diffbir --dir /root/rout/diffbir_tinyface
echo "=== DifFace tinyface $(date)"
cd /root/tools/DifFace && /root/venv_diff/bin/python inference_difface.py -i /root/rin/tinyface -o /root/rout/difface_tinyface --aligned --task restoration --bs 8 --use_fp16 > /root/log_difface_tinyface.txt 2>&1
cd $CODE && /workspace/lqfr_research/venv/bin/python -m src.restore_tinyface --method fromdir --tag difface --dir /root/rout/difface_tinyface/restored_faces
echo "=== TINY DONE $(date)"
