#!/bin/bash
# One-shot pod run: copy images to local disk, extract embeddings, run SCface experiment.
set -e
R=/workspace/lqfr_research
. $R/venv/bin/activate
mkdir -p /root/data/SCface /root/data/XQLFW
for d in metadata mugshot_frontal_cropped_all surveillance_cameras_all; do
  [ -d /root/data/SCface/$d ] || cp -r $R/datasets/SCface/$d /root/data/SCface/
done
[ -d /root/data/XQLFW/xqlfw_aligned_112 ] || cp -r $R/datasets/XQLFW/xqlfw_aligned_112 $R/datasets/XQLFW/xqlfw_pairs.txt $R/datasets/XQLFW/xqlfw_scores.txt /root/data/XQLFW/
echo "data copied"
for ds in scface xqlfw; do python -u -m src.extract --dataset $ds --config configs/paths_pod_fast.yaml; done
python -u run_scface.py --config configs/paths_pod_fast.yaml
echo RUN_DONE
