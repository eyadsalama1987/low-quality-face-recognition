#!/bin/bash
set -e
R=/workspace/lqfr_research
. $R/venv/bin/activate
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
cd $R/code
for m in none gfpgan; do python -u -m src.restore_tinyface --method $m; done
python -u -m src.restore_tinyface --method codeformer --w 0.5
python -u run_tinyface.py
echo EXTRA_DONE
