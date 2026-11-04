# GeoAlign-WAM 0.2 namespace migration

The distribution remains `geoalign-wam`. The installed Python package is now
`geoalign_wam`, with model classes `GeoAlignWAM`, `GeoAlignWAMJoint` and
`GeoAlignWAMIDM`. The data processor is `GeoAlignWAMProcessor`.

After updating a checkout, reinstall it with `python -m pip install -e '.[train]'`.
Use the current configs and entrypoints together; do not combine newly installed
code with an old copied Hydra `_target_` path. The default training commands
`task=geoalign_ws2c_s1` and `task=geoalign_ws2c_s2` are unchanged.

Model config names are `geoalign_wam`, `geoalign_wam_4d`,
`geoalign_wam_localwts`, `geoalign_wam_joint`, and `geoalign_wam_idm`.
Factories live in `geoalign_wam.runtime` and are named `create_geoalign_wam`,
`create_geoalign_wam_joint`, and `create_geoalign_wam_idm`.

The tensor names and model calculations were not changed by this rename. The
reader recognizes historical v1 LoRA tensor checkpoints as well as the new
`geoalign_wam_lora_v1` tag. New saves use only the new tag. The separate v2
real-robot archive is not merged by this update. Arbitrary pickled whole-model
objects and old Python import paths are not covered by this compatibility claim.

The original licenses, upstream credits and archival reference patch remain
intact. Historical provenance is documented in SOURCE_LINEAGE.md and the notices
appended to LICENSE; it is not an alternative project name.
