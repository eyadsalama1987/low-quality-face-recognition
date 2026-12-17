#!/bin/bash
# InterLCM (ICLR'25), authors' setting for aligned faces: 3-step encoders, --num_inference_steps 4, wavelet colour fix
M=/workspace/lqfr_research/models_restore; CODE=/workspace/lqfr_research/code
export OMP_NUM_THREADS=12 HF_HOME=/root/hf
il() {  # in name  -> /root/rout/<name>/restored_faces
  cd /root/tools/InterLCM && rm -rf "$2[wavelet]" && /root/venv_il/bin/python inference_InterLCM.py --has_aligned --num_inference_steps 4 \
    -i $1 -o $2 --visual_encoder_path $M/interlcm/visual_encoder_3step.pth --spatial_encoder_path $M/interlcm/spatial_encoder_3step.pth \
    --sd_path $M/sd15 --lcm_path $M/lcm_dreamshaper_v7 > /root/jobs/log_$2.txt 2>&1
  rm -rf /root/rout/$2; mkdir -p /root/rout && mv "/root/tools/InterLCM/$2[wavelet]/interlcm_3step" /root/rout/$2
}
embed() { cd $CODE && /workspace/lqfr_research/venv/bin/python -m src.$1 --method fromdir --tag $2 --dir $3; }
for ds in scface xqlfw tinyface; do
  mod=restore; [ $ds = tinyface ] && mod=restore_tinyface; [ $ds = xqlfw ] && mod=restore_xqlfw
  echo "=== InterLCM $ds $(date)"; il /root/rin/$ds interlcm_$ds; ls /root/rout/interlcm_$ds/restored_faces | wc -l
  embed $mod interlcm /root/rout/interlcm_$ds/restored_faces
done
# two more runs on the 4.20 m probes (the script has no seed option: run-to-run variability of its sampler)
while [ ! -d /root/rin/scface_far ]; do sleep 30; done
for r in 1 2; do echo "=== InterLCM rerun $r $(date)"; il /root/rin/scface_far interlcm_s$r; done
cp -r /root/rout/interlcm_scface /root/rout/interlcm_s1 /root/rout/interlcm_s2 /workspace/lqfr_research/restored_keep/
echo "=== IL DONE $(date)"
