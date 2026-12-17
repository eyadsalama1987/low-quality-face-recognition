#!/bin/bash
# OSDFace (CVPR'25) with the authors' settings (test.sh: fp32, --merge_lora, default seed 114)
M=/workspace/lqfr_research/models_restore; CODE=/workspace/lqfr_research/code
export OMP_NUM_THREADS=12 HF_HOME=/root/hf
osd() {  # in out [seed]
  cd /root/tools/OSDFace && /root/venv_osd/bin/python infer.py -i $1 -o $2 --pretrained_model_name_or_path $M/sd21base \
    --img_encoder_weight $M/osdface/associate_2.ckpt --ckpt_path $M/osdface --merge_lora ${3:+--seed $3} > /root/jobs/log_$(basename $2).txt 2>&1
}
embed() { cd $CODE && /workspace/lqfr_research/venv/bin/python -m src.$1 --method fromdir --tag $2 --dir $3; }
for ds in scface xqlfw tinyface; do
  mod=restore; [ $ds = tinyface ] && mod=restore_tinyface; [ $ds = xqlfw ] && mod=restore_xqlfw
  echo "=== OSDFace $ds $(date)"; osd /root/rin/$ds /root/rout/osdface_$ds; ls /root/rout/osdface_$ds | wc -l
  embed $mod osdface /root/rout/osdface_$ds
done
# seeds 1 and 2 on the 4.20 m probes (same far-probe list as restoration_diffusion/seeds.sh)
cd $CODE && /workspace/lqfr_research/venv/bin/python - <<'P'
import os
from src import datasets
from src.extract import load_cfg
cfg = load_cfg("configs/paths.yaml")
probes = [s for s in datasets.scface(cfg["scface_root"]) if s["domain"] == "L"]
os.makedirs("/root/rin/scface_far", exist_ok=True)
for i, s in enumerate(probes):
    if s["dist"] == 1:
        dst = f"/root/rin/scface_far/{i:05d}.png"
        if not os.path.exists(dst): os.symlink(f"/root/rin/scface/{i:05d}.png", dst)
print("far", len(os.listdir("/root/rin/scface_far")))
P
for sd in 1 2; do echo "=== OSDFace seed $sd $(date)"; osd /root/rin/scface_far /root/rout/osdface_s$sd $sd; done
mkdir -p /workspace/lqfr_research/restored_keep && cp -r /root/rout/osdface_scface /root/rout/osdface_s1 /root/rout/osdface_s2 /workspace/lqfr_research/restored_keep/
echo "=== OSD DONE $(date)"
