#!/bin/bash
# FRMDB + TinyFace: features (both extractors), TinyFace restoration, evaluation (pod).
set -e
R=/workspace/lqfr_research
. $R/venv/bin/activate
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
cd $R/code
python -u -m src.embed_extra --dataset frmdb --root $R/datasets/FRMDB/repo
python -u run_frmdb.py > ../frmdb_eval.log 2>&1 && echo FRMDB_EVAL_DONE
python -u -m src.embed_extra --dataset tinyface --root /root/data/TinyFace/tinyface
for m in none gfpgan; do python -u -m src.restore_tinyface --method $m; done
python -u -m src.restore_tinyface --method codeformer --w 0.5
python -u run_tinyface.py
echo EXTRA_DONE
