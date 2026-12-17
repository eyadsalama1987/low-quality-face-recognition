#!/bin/bash
# Clone the two newer restorers (OSDFace, CVPR 2025; InterLCM, ICLR 2025) into /root/tools
mkdir -p /root/tools && cd /root/tools
for r in jkwang28/OSDFace sen-mao/InterLCM; do n=${r#*/}; [ -d $n ] || git clone -q https://github.com/$r.git; done
# InterLCM imports basicsr.version, which the repository does not ship:
[ -f InterLCM/basicsr/version.py ] || printf "__version__ = \"1.3.2\"\n__gitsha__ = \"unknown\"\n" > InterLCM/basicsr/version.py
# Setup for two newer restorers (OSDFace CVPR'25, InterLCM ICLR'25). Weights on the network volume.
set -x
M=/workspace/lqfr_research/models_restore; mkdir -p $M
export HF_HOME=/root/hf
# --- venvs (system torch 2.8 cu128 for Blackwell) ---
python3 -m venv --system-site-packages /root/venv_osd
/root/venv_osd/bin/pip install -q diffusers==0.27.2 peft==0.12.0 transformers==4.37.2 accelerate huggingface_hub==0.25.2 \
  loralib einops gdown modelscope opencv-python-headless pytorch_wavelets PyWavelets icecream sentencepiece safetensors 2>&1 | tail -3
python3 -m venv --system-site-packages /root/venv_il
/root/venv_il/bin/pip install -q diffusers==0.28.2 transformers==4.40.2 huggingface_hub==0.25.2 accelerate lpips openai-clip scipy \
  opencv-python-headless six safetensors 2>&1 | tail -3
# --- OSDFace weights (Google Drive folder) + SD 2.1 base (ModelScope, as the authors advise) ---
cd $M; [ -d osdface ] || /root/venv_osd/bin/gdown -q --folder "https://drive.google.com/drive/folders/1Nci6KufB8t2Uj-6tobrw3S7kkfQUTLHV" -O osdface
ls -la osdface
[ -d sd21base ] || /root/venv_osd/bin/modelscope download --model stabilityai/stable-diffusion-2-1-base --local_dir sd21base \
   --exclude "*.ckpt" "*ema*" "v2-1_512*" 2>&1 | tail -2
ls sd21base
# --- InterLCM weights (GitHub release) + SD1.5 unet + LCM Dreamshaper v7 ---
mkdir -p interlcm && cd interlcm
for f in visual_encoder_3step.pth spatial_encoder_3step.pth; do [ -f $f ] || wget -q https://github.com/sen-mao/InterLCM/releases/download/v0.1.0/$f; done
ls -la; cd $M
/root/venv_il/bin/python - <<'P'
from huggingface_hub import snapshot_download
snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5", local_dir="/workspace/lqfr_research/models_restore/sd15",
                  allow_patterns=["unet/config.json","unet/diffusion_pytorch_model.safetensors","model_index.json"])
snapshot_download("SimianLuo/LCM_Dreamshaper_v7", local_dir="/workspace/lqfr_research/models_restore/lcm_dreamshaper_v7",
                  allow_patterns=["*.json","*.txt","*.safetensors"], ignore_patterns=["*.bin"])
print("hf done")
P
du -sh $M/*
echo SETUP_NEW_DONE
/root/venv_osd/bin/pip install -q matplotlib imageio pytorch_lightning
