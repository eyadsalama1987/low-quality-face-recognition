#!/bin/bash
# AdaFace IR-101 (WebFace12M) through the same pipeline as buffalo_l (pod).
set -e
R=/workspace/lqfr_research
. $R/venv/bin/activate
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
M=$R/models_ext/adaface_ir101_webface12m
cd $R/code
python -u -m src.extract_adaface --model_dir $M --out_dir $R/work_adaface
# detector-aligned variant: feats <- feats_detector
python - <<PY
import numpy as np
d = dict(np.load("$R/work_adaface/scface_feats.npz")); d["feats"] = d["feats_detector"]
import os; os.makedirs("$R/work_adaface_det", exist_ok=True)
np.savez("$R/work_adaface_det/scface_feats.npz", **d)
PY
for V in adaface adaface_det; do
  rm -rf $R/code_$V && cp -r $R/code $R/code_$V && rm -rf $R/code_$V/results && mkdir -p $R/code_$V/results
  sed "s#work_dir: .*#work_dir: $R/work_$V#" $R/code/configs/paths.yaml > $R/code_$V/configs/paths.yaml
done
cp $R/work_adaface/xqlfw_feats.npz $R/work_adaface_det/ 2>/dev/null || true
cd $R/code_adaface
for s in run_scface.py run_selfcal.py run_fusion.py run_xqlfw.py; do echo "== adaface $s"; python -u $s > /dev/null; done
cd $R/code_adaface_det
for s in run_scface.py run_selfcal.py run_fusion.py; do echo "== adaface_det $s"; python -u $s > /dev/null; done
echo ADAFACE_DONE
