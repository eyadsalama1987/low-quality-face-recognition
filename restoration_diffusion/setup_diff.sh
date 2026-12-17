#!/bin/bash
set -x
mkdir -p /root/tools /root/weights && cd /root/tools
git clone -q https://github.com/XPixelGroup/DiffBIR.git
git clone -q https://github.com/zsyOAOA/DifFace.git
ls DiffBIR DifFace
cat DiffBIR/requirements.txt; echo ----; cat DifFace/requirements.txt 2>/dev/null | head -40
grep -n "add_argument" DiffBIR/inference.py | head -60
