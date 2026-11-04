# Method and implementation map

## Inputs and representation

The two-camera recipe consumes an instruction, proprioception, and agentview/wrist RGB with pointmaps. Pointmaps encode XYZ in the robot base frame. The canonical image canvas is `[RGB_agentview | RGB_wrist | PM_agentview | PM_wrist]`, 224 × 896. The VAE encodes RGB and pointmap halves independently, after which the latent halves are concatenated. Text uses the inherited T5 encoder or cached embeddings; there is no added VLM.

## Joint world-action model

`src/geoalign_wam/models/wan22/geoalign_wam.py`, `mot.py` and `wan_video_dit.py` implement the coupled video and action experts. Modality embeddings distinguish RGB and geometry while preserving the shared spatial arrangement. The standard policy can predict actions through its action expert. Joint inference additionally returns imagined future RGB/pointmap frames.

## Geometry-to-action alignment

`action_from_4d.py` pools the current observation latent and reconstructed clean future latent into context tokens. The alignment head conditions on those tokens, text, noisy actions and the diffusion timestep. Its target is the **same action flow velocity** as the action expert, not ground-truth future geometry and not a success label.

`training_loss` reconstructs the clean future as `z_clean_hat = x_sigma - sigma * v_hat`. The loss adds `lambda_align * L_align` to the inherited losses. Padding masks are applied to the action flow target. S1 uses detached future latents; S2 enables gradients into the video expert. These are supported recipes, not a claim that every historical checkpoint followed a sequential S1→S2 schedule.

`infer_joint(return_align_action=True)` exposes an optional imagine-then-invert ODE path returning `align_action`. It must be requested explicitly. The standard closed-loop evaluator uses the main action expert; publishing the head does not imply this optional path has been benchmarked.

## Scope

The architecture diagram describes implemented components. Performance gains, robustness and necessity of imagination remain claims to establish with the final evaluation. Training supervision and inference inputs are distinguished in the editable figure.
