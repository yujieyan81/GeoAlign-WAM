# GeoAlign-WAM

**Geometry-aligned world-action modeling for robotic manipulation.**

[Project page](https://geoalign-wam.yujieyan81.chatgpt.site) · [中文说明](README_zh.md) · [Setup](docs/SETUP.md) · [Data](docs/DATA.md) · [Method](docs/METHOD.md)

<img src="docs/figures/architecture.svg" alt="GeoAlign-WAM architecture" width="100%">

GeoAlign-WAM augments a FastWAM world-action model with robot-base-frame pointmaps and a geometry-to-action alignment objective. A dual-stream video expert models RGB and pointmap futures. An auxiliary head predicts the action flow target from the predicted clean 4D latent, grounding the learned dynamics in action.

This is the initial source release of the migrated research code. The manuscript, author list, model weights and processed datasets have not been released. The website shows selected simulation rollouts, rather than aggregate benchmark claims. See [release status](docs/RELEASE_STATUS.md) for what has actually been checked.

## Quick start

```bash
git clone https://github.com/yujieyan81/GeoAlign-WAM.git
cd GeoAlign-WAM
conda create -n geoalign-wam python=3.10 -y
conda activate geoalign-wam
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[train]'
python scripts/check_release.py
```

The full model requires Linux, an NVIDIA GPU, model assets and prepared data. A source/configuration check is also available without the model dependencies: `pip install hydra-core==1.3.2` followed by `python scripts/check_release.py`.

## Training

After preparing model assets and the 4D LeRobot dataset ([instructions](docs/SETUP.md)):

```bash
export GEOALIGN_DATA_ROOT=/absolute/path/to/processed-datasets
export DIFFSYNTH_MODEL_BASE_PATH=/absolute/path/to/checkpoints
# First inspect the fully composed configuration.
python scripts/train.py task=geoalign_ws2c_s2 --cfg job
# S1 detaches predicted geometry; S2 allows alignment gradients into the world model.
TASK=geoalign_ws2c_s2 NPROC=1 bash scripts/train.sh max_steps=2
```

The first-use batch size is 1; it is not a throughput recommendation. LoRA is applied to the video attention projections while the action expert, proprioception, modality embeddings and alignment head remain trainable. Historical recipes are retained under `configs/task/`. Match the checkpoint's exact recipe for evaluation.

## Evaluation

Install LIBERO and its assets separately, then use a matching checkpoint and normalization statistics:

```bash
export CKPT=/absolute/path/to/step_009500.lora.pt
export STATS=/absolute/path/to/dataset_stats.json
bash scripts/eval_libero.sh EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=4
```

Weights are not bundled. The command is an entrypoint example, not a claim that a fresh GPU reproduction has passed. The auxiliary head also supports an experimental `infer_joint(return_align_action=True)` path; the standard evaluator uses the action expert. See [method details](docs/METHOD.md).

## Repository

| Directory | Contents |
| --- | --- |
| `src/fastwam/` | Inherited FastWAM backend, dual-stream model and alignment head |
| `configs/` | Model, data, baseline and alignment training recipes |
| `scripts/` | Portable train/eval launchers, asset preparation and release checks |
| `data_preparation/` | LIBERO RGB/pointmap export, reprojection, conversion and latent encoding |
| `experiments/libero/` | Closed-loop evaluation and common utilities |
| `docs/` | Installation, data conventions, source lineage and editable figures |
| `website/` | Static project page; serves without a build step |

## Acknowledgements and license

The implementation builds on [FastWAM](https://github.com/yuantianyuan01/FastWAM), Wan2.2 and LeRobot, with LIBERO for simulation and optional Uni3C/PyTorch3D reprojection. The internal `fastwam` import namespace is retained for checkpoint compatibility. The inherited MIT license and upstream notices are preserved; third-party model weights, datasets and assets retain their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
