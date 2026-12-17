#!/bin/bash
# Restore all SCface probes with each baseline and embed them (GPU).
R=/workspace/lqfr_research
. $R/venv/bin/activate
cd $R/code
python -u -m src.restore --method none
python -u -m src.restore --method gfpgan
for w in 0.3 0.5 0.7 1.0; do python -u -m src.restore --method codeformer --w $w; done
echo RESTORATION_DONE
