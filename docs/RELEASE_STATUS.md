# Initial source release status

This repository is an initial code release while the manuscript is being prepared.

## Checks provided

`scripts/check_release.py` compiles the Python source in memory, composes the portable S1/S2 Hydra configurations, verifies the RGB/pointmap layout and gradient settings, checks local path portability, and scans tracked candidate files for common credential patterns and accidental model/data binaries. It does not instantiate the full model or download assets.

Additional execution results are recorded in the accompanying `release_validation.json` when available. A passing source/configuration check is not a completed end-to-end reproduction.

## Remaining research validation

- Fresh Linux/CUDA installation, full model loading and a real-data training step.
- Checkpoint-specific action/geometry normalization and closed-loop evaluation.
- Complete final benchmark protocol, baseline comparisons and ablations.
- Weight and dataset hosting, manuscript, author list and citation metadata.
- Reconciliation of the separate real-robot variant before deployment.

## Demo provenance

The project page uses selected archived **simulation** episodes from the 2026-10-12 case export: a standard LIBERO spatial task, a viewpoint-shift case from LIBERO-plus and an occlusion case. They are successful examples, not an unbiased benchmark sample. The cloud visualization is reconstructed from simulator depth; it is not a predicted point cloud. The separate imagination panel compares a model prediction with a recorded future. No overall success-rate claim is inferred from these clips.
