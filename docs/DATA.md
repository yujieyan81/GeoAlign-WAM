# Data contract

## Two-camera workspace recipe

Inputs are RGB, metric depth, camera intrinsics/extrinsics, instruction, robot proprioception and action demonstrations. Depth is unprojected to robot-base-frame XYZ. Geometry is not inferred from future ground truth at policy inference time.

The fixed workspace export uses center `(0.531, 0.063, 0.214)` metres and isotropic scale `0.5793` metres:

`encoded_xyz = (clip((xyz - center) / scale, -1, 1) + 1) * 127.5`.

Use `PM_NORM_MODE=workspace PM_WS_CENTER=0.531,0.063,0.214 PM_WS_SCALE=0.5793` during export. The evaluation wrapper specifies the same center through workspace bounds and `PM_INPUT_SCALE`. If a checkpoint used a different convention, override both preprocessing and evaluation parameters together. Do not transfer these constants to a different robot without calibration.

The LeRobot image keys are `image`, `wrist_image`, `image_pointmap`, `wrist_image_pointmap`. Their order is significant: two RGB panels followed by two geometry panels. Actions have 7 dimensions; proprioception has 8. Use the checkpoint's exact action/state normalization statistics.

## Preparation pipeline

1. `data_preparation/phase0_render_gt.py WORKER NWORK HDF5 OUT` replays demonstrations and exports aligned RGB, pointmaps, actions and state. Set the fixed workspace environment variables above.
2. Optional virtual views use `phase1_holey_firstframe.py`. Only observed points are reprojected into the conditioning frame; unobserved views must not be filled with ground truth at inference. Uni3C and PyTorch3D are separate dependencies.
3. `phase2_to_lerobot.py PHASE0 OUT` creates the LeRobot representation. Inspect the selected camera layout against the task configuration.
4. `phase3_vae_latent.py PHASE0 OUT` provides the archived optional VAE encoding path. Precomputed cache use is deliberately not enabled in the portable training launcher.

The preprocessing scripts include multiple historical view layouts; the two-camera path is the primary documented recipe. Full rendering/conversion has not been rerun as part of packaging.

## Splits and integrity

Keep train/validation partitioning consistent with cached indices and reported protocols. The archived alignment recipes use a 0.01 validation fraction; some historical launch scripts overrode it to 0.0. Those launches and their caches are not interchangeable. Full datasets, private raw episodes, latent caches and model weights are excluded from Git.
