#!/bin/bash
# waits for the face export, then runs DiffBIR and DifFace on each dataset and embeds the results
while pgrep -f "dump.s[h]" >/dev/null; do sleep 30; done
export HF_HOME=/root/hf OMP_NUM_THREADS=16
CODE=/workspace/lqfr_research/code
embed() {  # dataset tag dir
  cd $CODE && /workspace/lqfr_research/venv/bin/python -m src.$1 --method fromdir --tag $2 --dir $3
}
for ds in scface tinyface xqlfw; do
  mod=restore; [ $ds = tinyface ] && mod=restore_tinyface; [ $ds = xqlfw ] && mod=restore_xqlfw
  echo "=== DiffBIR $ds $(date)"
  cd /root/tools/DiffBIR && /root/venv_diff/bin/python -u inference.py --task face --upscale 1 --version v2.1 \
     --captioner none --cfg_scale 8 --noise_aug 0 --input /root/rin/$ds --output /root/rout/diffbir_$ds > /root/log_diffbir_$ds.txt 2>&1
  embed $mod diffbir /root/rout/diffbir_$ds
  echo "=== DifFace $ds $(date)"
  cd /root/tools/DifFace && /root/venv_diff/bin/python inference_difface.py -i /root/rin/$ds -o /root/rout/difface_$ds \
     --aligned --task restoration --bs 8 --use_fp16 > /root/log_difface_$ds.txt 2>&1
  embed $mod difface /root/rout/difface_$ds/restored_faces
done
echo "=== ALL DONE $(date)"
