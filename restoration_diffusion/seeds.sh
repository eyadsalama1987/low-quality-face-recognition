#!/bin/bash
while pgrep -f "tiny_after.s[h]" >/dev/null || pgrep -f "run_diff.s[h]" >/dev/null; do sleep 60; done
export HF_HOME=/root/hf OMP_NUM_THREADS=16
CODE=/workspace/lqfr_research/code
cd $CODE && /workspace/lqfr_research/venv/bin/python - <<'P'
import os
from src import datasets
from src.extract import load_cfg
cfg = load_cfg("configs/paths.yaml")
probes = [s for s in datasets.scface(cfg["scface_root"]) if s["domain"] == "L"]
os.makedirs("/root/rin/scface_far", exist_ok=True)
n = 0
for i, s in enumerate(probes):
    if s["dist"] == 1:
        dst = f"/root/rin/scface_far/{i:05d}.png"
        if not os.path.exists(dst):
            os.symlink(f"/root/rin/scface/{i:05d}.png", dst)
        n += 1
print("far probes", n)
P
for sd in 1 2; do
  echo "=== DiffBIR seed $sd $(date)"
  cd /root/tools/DiffBIR && /root/venv_diff/bin/python -u inference.py --task face --upscale 1 --version v2.1 --captioner none --cfg_scale 8 --noise_aug 0 --seed $sd --input /root/rin/scface_far --output /root/rout/diffbir_s$sd > /root/log_diffbir_s$sd.txt 2>&1
  echo "=== DifFace seed $sd $(date)"
  cd /root/tools/DifFace && /root/venv_diff/bin/python inference_difface.py -i /root/rin/scface_far -o /root/rout/difface_s$sd --aligned --task restoration --bs 8 --use_fp16 --seed $sd > /root/log_difface_s$sd.txt 2>&1
done
cd $CODE && /workspace/lqfr_research/venv/bin/python run_seed_variability.py --runs \
  diffbir=/root/rout/diffbir_scface,/root/rout/diffbir_s1,/root/rout/diffbir_s2 \
  difface=/root/rout/difface_scface/restored_faces,/root/rout/difface_s1/restored_faces,/root/rout/difface_s2/restored_faces
echo "=== SEEDS DONE $(date)"
