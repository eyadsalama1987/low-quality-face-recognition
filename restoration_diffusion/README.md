# DiffBIR and DifFace runs (recovered scripts)

The two diffusion-based restorers were run as separate programs, outside `src/`:
`src/restore*.py --method dump` writes every aligned 512 × 512 probe face, the external
program restores the folder, and `--method fromdir --tag <name>` reads the restored faces
back, maps them to the ArcFace template and extracts features (see `Dump` / `FromDir`
in `src/restore.py`).

The shell scripts in this folder are the copies that were uploaded to and run on the
RunPod pod on 16 November 2026. They are kept unchanged (paths are those of the pod:
`/root/...` on the container disk, `/workspace/lqfr_research/...` on the network volume).

| Script | Role |
|---|---|
| `setup_diff.sh` | clones DiffBIR and DifFace into `/root/tools` |
| `venv_diff.sh` | separate Python venv for the two restorers and their packages |
| `test_diff.sh`, `test_difface.sh` | smoke test on four faces; `test_diff.sh` also patches basicsr for torchvision ≥ 0.17 (`functional_tensor` → `functional`) |
| `dump.sh` | writes the aligned faces of SCface, TinyFace and XQLFW (`--method dump`) |
| `run_diff.sh` | DiffBIR and DifFace on SCface, TinyFace and XQLFW with the default seeds, then feature extraction (`--method fromdir`) |
| `tiny_after.sh` | TinyFace probes again after the main queue (same commands) |
| `seeds.sh` | SCface 4.20 m probes with seeds 1 and 2, then `run_seed_variability.py` |

Settings used (from the scripts): DiffBIR `inference.py --task face --upscale 1
--version v2.1 --captioner none --cfg_scale 8 --noise_aug 0` (sampling steps left at the
script default, 10 at the time of the run; seed default 231, or `--seed 1` / `--seed 2`);
DifFace `inference_difface.py --aligned --task restoration --bs 8 --use_fp16` (seed default
12345, or `--seed 1` / `--seed 2`). `--use_fp16` (half-precision inference) is the only
option beyond the defaults.

## Versions: what is known and what is not

Recovered from the session logs of the run:

- PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128 (system packages of the pod image,
  inherited by the venv through `--system-site-packages`); Python 3.12;
  transformers 4.37.2 (pinned in `venv_diff.sh`).
- DiffBIR `inference.py` default `--steps 10` (printed from the cloned source); the
  sampler progress bars of the runs show 10/10 steps.
- Completion markers in the logs: `ALL DONE Mon Nov 16 20:25:03 UTC 2026` (`run_diff.sh`),
  `SEEDS DONE Mon Nov 16 22:51:18 UTC 2026` (`seeds.sh`).
- GPU: the pod session of that day reported `NVIDIA GeForce RTX 5090`. The other
  experiments ran on several RunPod pods; the sessions of 11–16 November reported
  `NVIDIA RTX PRO 4500 Blackwell`, one session `NVIDIA GeForce RTX 4090`, and those of
  16–17 November `NVIDIA GeForce RTX 5090`. Which pod ran which experiment was not
  recorded per experiment, and GPU logs were not saved as files.

Not recovered (limitation):

- The exact commits of the DiffBIR and DifFace repositories: both were cloned from the
  default branch on 16 November 2026 without recording `git rev-parse HEAD`, and the
  container disk (`/root/tools`) did not persist after the pod was stopped.
- The versions of the unpinned pip packages in `venv_diff.sh` (no `pip freeze` was
  saved) and of the model weights downloaded automatically by the two programs.

## OSDFace and InterLCM (run on 17 December 2026)

The two newer restorers were run in the same way (dump → restore the folder → `--method fromdir`),
each in its own Python venv on top of the system PyTorch 2.8 (CUDA 12.8, needed for the
Blackwell GPU of that pod).

| Script | Role |
|---|---|
| `setup_new_restorers.sh` | clones OSDFace and InterLCM, creates the venvs, downloads OSDFace weights + Stable Diffusion 2.1 base, InterLCM 3-step encoders + SD 1.5 UNet + LCM Dreamshaper v7 |
| `run_osdface.sh` | OSDFace on SCface, XQLFW and TinyFace with the authors' settings (`infer.py --merge_lora`, fp32, default seed 114), then seeds 1 and 2 on the 4.20 m probes |
| `run_interlcm.sh` | InterLCM on the three datasets (`inference_InterLCM.py --has_aligned --num_inference_steps 4`, 3-step encoders, wavelet colour fix), then two further runs on the 4.20 m probes (the script has no seed option) |

InterLCM writes to `<output>[wavelet]/interlcm_3step` relative to its own folder, so the
script passes a bare name and moves the result to `/root/rout/<name>`. The seed reruns of
both restorers are evaluated with `run_seed_variability.py`.
