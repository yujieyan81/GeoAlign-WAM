# Source lineage

This release is assembled from the user's migrated A100 archive, originally named Point4D-WAM. Exact original file hashes are retained in the local release records; no original working directory is modified.

| Released component | Archived source |
| --- | --- |
| Model, alignment head, trainer, recipes | `FastWAM_alignc/src`, `configs`, selected `scripts` |
| Pointmap geometry and preparation | `Point4D-WAM/data` |
| LIBERO policy evaluation | `FastWAM_alignc/experiments/libero` |
| Real-robot reference changes | Patch from the alignc backend to `Point4D-WAM/third_party/FastWAM/src/fastwam` |

The main package intentionally uses the alignment implementation. The later real-robot branch is not silently merged into it. `reference/real_robot_variant.patch` is an archival difference, not a patch to apply to this sanitized tree for immediate deployment; review against the original alignment tree. No physical robot is connected or controlled by packaging.

Packaging changes: project name and documentation; portable dataset paths; portable evaluator geometry imports; local debug output paths; explicit missing dependencies; opt-in experiment tracking; batch-1 aliases; launchers and source/config checks; updated alignment-head docstring. Model computations and historical hyperparameter values remain inherited.

On 2026-11-04, the released Python namespace was migrated from `fastwam` to `geoalign_wam`, model classes and factory functions were renamed, and Hydra targets/model filenames and logging project names were updated together. Current documentation and entrypoints use GeoAlign-WAM. The archival patch above remains unchanged and still refers to original source paths. The checkpoint reader retains the original v1 adapter tag solely for compatibility; newly written adapters use `geoalign_wam_lora_v1`. The old import namespace is no longer installed. See NAMESPACE_MIGRATION.md for upgrade instructions.

The source snapshots contain broader abandoned experiments. Diagnostic scripts, patch-in-place tools, logs, cached/generated data, Git history, checkpoints and unrelated third-party source trees are excluded from the public package. This initial source release does not assert final manuscript reproducibility.
