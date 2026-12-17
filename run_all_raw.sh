#!/bin/bash
# Re-run every SCface / XQLFW experiment and save per-split values (results/raw/*.json).
# Run on the pod from /workspace/lqfr_research/code. Detector variant runs in ../code_det.
set -e
R=/workspace/lqfr_research
. $R/venv/bin/activate
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
cd $R/code
for s in run_scface.py run_restoration_eval.py run_selfcal.py run_synth.py run_fusion.py run_adaptive.py run_xqlfw.py; do
  echo "== $s"; python -u $s > /dev/null
done
for s in run_xqlfw_calib.py run_xqlfw_restoration.py; do
  echo "== $s"; python -u $s --config configs/paths_pod_fast.yaml > /dev/null
done
cp run_scface.py run_selfcal.py run_fusion.py $R/code_det/ && mkdir -p $R/code_det/src && cp src/raw.py $R/code_det/src/
cd $R/code_det
for s in run_scface.py run_selfcal.py run_fusion.py; do echo "== det $s"; python -u $s > /dev/null; done
echo ALL_RAW_DONE
