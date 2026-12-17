#!/bin/bash
. /root/venv_diff/bin/activate
cd /root/tools/DifFace
time python inference_difface.py -i /root/rtest/in -o /root/rtest/difface --aligned --task restoration --bs 4 --use_fp16 2>&1 | tail -15
find /root/rtest/difface | head
tail -2 /root/dump.log
