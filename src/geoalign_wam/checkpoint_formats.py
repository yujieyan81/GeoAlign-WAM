"""Checkpoint tags, including the read-only legacy adapter format."""

LORA_FORMAT = "geoalign_wam_lora_v1"
# Historical weight files keep this tag. Do not rewrite users' checkpoints.
LEGACY_LORA_FORMATS = frozenset({"fastwam_lora_v1"})


def is_lora_checkpoint(payload):
    if not isinstance(payload, dict):
        return False
    tag = payload.get("format")
    return isinstance(tag, str) and tag in LEGACY_LORA_FORMATS | {LORA_FORMAT}
