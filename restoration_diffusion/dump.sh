#!/bin/bash
cd /workspace/lqfr_research/code && . ../venv/bin/activate
export OMP_NUM_THREADS=16
python -m src.restore --method dump --dir /root/rin/scface
python -m src.restore_tinyface --method dump --dir /root/rin/tinyface
python -m src.restore_xqlfw --method dump --dir /root/rin/xqlfw
ls /root/rin/scface | wc -l; ls /root/rin/tinyface | wc -l; ls /root/rin/xqlfw | wc -l
