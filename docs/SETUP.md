# Installation and model assets

Use Python 3.10 or 3.11 on Linux with NVIDIA CUDA. The archived stack used PyTorch 2.7.1 / torchvision 0.22.1 with CUDA 12.8. Create an isolated environment and install the CUDA PyTorch wheels before `pip install -e '.[train]'`. `peft` and `ftfy`, imported by the research code, are included explicitly in this package.

## Model preparation

Set `DIFFSYNTH_MODEL_BASE_PATH` to your model directory. The inherited loader uses Wan-AI/Wan2.2-TI2V-5B and the Wan2.1 T5 tokenizer/text encoder components. Download model assets through their original providers and accept their applicable terms yourself. No checkpoint is embedded in this repository.

Prepare the inherited ActionDiT initialization:

```bash
mkdir -p checkpoints
python scripts/preprocess_action_dit_backbone.py --model-config configs/model/fastwam_4d.yaml --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt --device cuda --dtype bfloat16
```

This initialization is not a trained GeoAlign-WAM checkpoint. For training, either place it at that relative path or override `model.action_dit_pretrained_path=/your/file.pt`.

## Simulator

Install LIBERO from its official repository, plus its matching robosuite/MuJoCo versions and assets. Follow LIBERO's configuration setup. The original FastWAM recipe uses MuJoCo 3.3.2. Install FFmpeg for video decoding. Simulator forks such as LIBERO-plus and LIBERO-Occ require their own task definitions and assets; they are not vendored here.

```bash
mkdir -p third_party
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
python -m pip install -e third_party/LIBERO
```

Follow upstream installation instructions for additional requirements. For extra virtual views, install Uni3C, PyTorch3D and kornia and set `UNI3C_DIR`; the primary two-camera recipe does not invoke that reprojection code.

## Data and text embeddings

Prepare 4D data according to DATA.md, then set `GEOALIGN_DATA_ROOT` so `libero_spatial_4d_lerobot_workspace` is beneath it. The original 2D FastWAM dataset alone does not supply pointmap streams. Precompute text embeddings before training with `python scripts/precompute_text_embeds.py task=geoalign_ws2c_s2`. Override the text cache path in Hydra if needed.

Inspect a configuration with `--cfg job` before starting a run. Historical precomputed latent caches are excluded: their index mapping, task, validation fraction and VAE settings must match exactly. The portable launcher refuses an inherited LATENT_CACHE_DIR to avoid silently consuming a stale cache.

Multi-GPU runs use Accelerate/DeepSpeed. An archived ZeRO-2 configuration is in `scripts/accelerate_configs/`; review its batch and offload settings for your machine. No GPUs or paid resources are allocated by the installation or release-check scripts.
