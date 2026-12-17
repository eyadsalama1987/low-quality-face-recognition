#!/bin/bash
# Re-run the main SCface experiments with detector-aligned features (fully automatic pipeline)
R=/workspace/lqfr_research
. $R/venv/bin/activate
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
mkdir -p $R/work_det
python - <<PY
import numpy as np
d = dict(np.load("$R/work/scface_feats.npz"))
d["feats"] = d["feats_detector"]
np.savez("$R/work_det/scface_feats.npz", **d)
print("detected:", d["detected"].sum(), "of", len(d["detected"]))
PY
rm -rf $R/code_det && cp -r $R/code $R/code_det && rm -rf $R/code_det/results && mkdir $R/code_det/results
sed "s#work_dir: .*#work_dir: $R/work_det#" $R/code/configs/paths.yaml > $R/code_det/configs/paths.yaml
cd $R/code_det
python -u run_scface.py && python -u run_selfcal.py && python -u run_fusion.py
echo DET_DONE
