"""LoRA fine-tuning utilities for the GeoAlignWAM 4D MoT world model.

Borrowed from 4DNeX video-LoRA recipe (rank 64 / alpha 32, attention-only),
mapped to GeoAlignWAM's DiffSynth-style Wan2.2 DiT + MoT(video, action).

LoRA is applied ONLY to the VIDEO expert attention (self+cross q/k/v/o).
FULL-trainable alongside LoRA: action expert + video learnable_domain_embeddings
(demb) + proprio_encoder. Frozen: video backbone (ffn/patch/head), VAE, text.

Checkpoint saves ONLY trainable tensors (LoRA adapter + demb + action + proprio).
"""
from __future__ import annotations

import torch
from peft import LoraConfig, inject_adapter_in_model

from .utils.logging_config import get_logger
from .checkpoint_formats import LORA_FORMAT

logger = get_logger(__name__)

# PEFT re.fullmatch regex -> ONLY video expert attention projections.
# Skips action expert (mixtures.action.*), ffn (.0/.2), and norms (norm_q/norm_k).
DEFAULT_TARGET = r".*mixtures\.video\.blocks\.\d+\.(self_attn|cross_attn)\.[qkvo]"


def _get(cfg, key, default):
    try:
        v = cfg.get(key, default) if hasattr(cfg, "get") else getattr(cfg, key, default)
    except Exception:
        v = default
    return default if v is None else v


def inject_lora(model, lora_cfg):
    """Inject LoRA into model.dit (MoT) video-expert attention; set trainable flags. Idempotent."""
    if getattr(model, "_lora_injected", False):
        set_lora_train_mode(model)
        return model
    rank = int(_get(lora_cfg, "rank", 64))
    alpha = int(_get(lora_cfg, "alpha", 32))
    dropout = float(_get(lora_cfg, "dropout", 0.0))
    target = _get(lora_cfg, "target_modules", DEFAULT_TARGET)
    peft_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        init_lora_weights=True,
        target_modules=target,
        bias="none",
    )
    inject_adapter_in_model(peft_cfg, model.dit)
    model._lora_injected = True
    model._lora_cfg = {"rank": rank, "alpha": alpha, "dropout": dropout, "target_modules": target}
    n_lora = sum(p.numel() for name, p in model.dit.named_parameters() if "lora_" in name)
    logger.info("[LoRA] injected r=%d alpha=%d dropout=%.2f target=%s  lora_params=%.3fM",
                rank, alpha, dropout, str(target), n_lora / 1e6)
    set_lora_train_mode(model)
    return model


def set_lora_train_mode(model):
    """Freeze all; enable LoRA params + video demb + action expert + proprio encoder."""
    model.eval()
    model.requires_grad_(False)
    n_lora = 0
    for name, p in model.dit.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)
            n_lora += 1
    ve = getattr(model, "video_expert", None)
    if ve is not None and hasattr(ve, "learnable_domain_embeddings"):
        ve.learnable_domain_embeddings.requires_grad_(True)
    ae = getattr(model, "action_expert", None)
    if ae is not None:
        ae.requires_grad_(True)
        ae.train()
    pe = getattr(model, "proprio_encoder", None)
    if pe is not None:
        pe.requires_grad_(True)
        pe.train()
    ah = getattr(model, "action_from_4d_head", None)
    if ah is not None:
        ah.requires_grad_(True)
        ah.train()
    model.dit.train()  # enable LoRA dropout; base weights stay frozen via requires_grad=False
    if n_lora == 0:
        raise RuntimeError("[LoRA] no lora_ params trainable -- target_modules matched nothing.")
    return model


def lora_trainable_params(model):
    seen, params = set(), []

    def _add(module):
        for p in module.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)

    _add(model.dit)
    pe = getattr(model, "proprio_encoder", None)
    if pe is not None:
        _add(pe)
    ah = getattr(model, "action_from_4d_head", None)
    if ah is not None:
        _add(ah)
    return params


def lora_trainable_report(model):
    n_tr = sum(p.numel() for p in lora_trainable_params(model))
    n_all = sum(p.numel() for p in model.parameters())
    return n_tr, n_all


def save_lora_checkpoint(model, path):
    """Save ONLY trainable tensors: LoRA adapter + demb + action expert + proprio."""
    sd = {"format": LORA_FORMAT}
    sd["lora_cfg"] = getattr(model, "_lora_cfg", None)
    sd["lora"] = {name: p.detach().cpu() for name, p in model.dit.named_parameters() if "lora_" in name}
    ve = getattr(model, "video_expert", None)
    if ve is not None and hasattr(ve, "learnable_domain_embeddings"):
        sd["demb"] = ve.learnable_domain_embeddings.detach().cpu()
    ae = getattr(model, "action_expert", None)
    if ae is not None:
        sd["action_expert"] = {k: v.detach().cpu() for k, v in ae.state_dict().items()}
    pe = getattr(model, "proprio_encoder", None)
    if pe is not None:
        sd["proprio"] = {k: v.detach().cpu() for k, v in pe.state_dict().items()}
    ah = getattr(model, "action_from_4d_head", None)
    if ah is not None:
        sd["action_from_4d_head"] = {k: v.detach().cpu() for k, v in ah.state_dict().items()}
    torch.save(sd, path)
    return path


def load_lora_checkpoint(model, path, lora_cfg=None):
    """Load adapter tensors from current or historical v1 checkpoints."""
    sd = torch.load(path, map_location="cpu")
    if not getattr(model, "_lora_injected", False):
        inject_lora(model, lora_cfg or sd.get("lora_cfg") or {})
    _res = model.dit.load_state_dict(sd["lora"], strict=False)
    _model_lora_keys = {_n for _n, _ in model.dit.named_parameters() if "lora_" in _n}
    _saved_lora_keys = set(sd["lora"].keys())
    _missing_lora = _model_lora_keys - _saved_lora_keys
    _extra_lora = _saved_lora_keys - _model_lora_keys
    if _missing_lora or _extra_lora:
        raise RuntimeError(
            "[LoRA-LOAD] incomplete/mismatched LoRA adapter load: missing=%d extra=%d "
            "(saved=%d model=%d). The checkpoint's LoRA rank/alpha/target likely differ from "
            "the injection config -- a silent strict=False partial-load would leave untrained "
            "LoRA on some layers. sample_missing=%s sample_extra=%s" % (
                len(_missing_lora), len(_extra_lora), len(_saved_lora_keys), len(_model_lora_keys),
                sorted(_missing_lora)[:2], sorted(_extra_lora)[:2],
            )
        )
    _unexp = list(getattr(_res, "unexpected_keys", []))
    _nzB = sum(1 for _n, _p in model.dit.named_parameters() if "lora_B" in _n and float(_p.detach().float().abs().sum()) > 0)
    _demb_n = float(model.video_expert.learnable_domain_embeddings.detach().float().norm()) if getattr(model, "video_expert", None) is not None and hasattr(model.video_expert, "learnable_domain_embeddings") else -1
    print(f"[LoRA-LOAD] saved_lora={len(sd['lora'])} unexpected={len(_unexp)} nonzero_lora_B_in_model={_nzB} demb_norm_preExtras={_demb_n:.3f}", flush=True)
    if _unexp[:1]: print(f"[LoRA-LOAD] sample unexpected key: {_unexp[0]}", flush=True)
    if _nzB == 0:
        _mk = [n for n,_ in model.dit.named_parameters() if "lora_B" in n][:1]
        print(f"[LoRA-LOAD] sample MODEL lora_B key: {_mk[0] if _mk else None}", flush=True)
    if "demb" in sd and getattr(model, "video_expert", None) is not None:
        model.video_expert.learnable_domain_embeddings.data.copy_(sd["demb"])
    if "action_expert" in sd and getattr(model, "action_expert", None) is not None:
        model.action_expert.load_state_dict(sd["action_expert"])
    if "proprio" in sd and getattr(model, "proprio_encoder", None) is not None:
        model.proprio_encoder.load_state_dict(sd["proprio"])
    ah = getattr(model, "action_from_4d_head", None)
    if ah is not None:
        if "action_from_4d_head" in sd:
            ah.load_state_dict(sd["action_from_4d_head"], strict=True)
        else:
            logger.warning("[LoRA] checkpoint has no `action_from_4d_head`; keeping fresh head params.")
    elif "action_from_4d_head" in sd:
        logger.warning("[LoRA] checkpoint contains `action_from_4d_head` but align head is disabled; ignoring.")
    try:
        import torch as _t
        _da = float(model.video_expert.learnable_domain_embeddings.detach().float().norm())
        _aek = list(sd.get("action_expert", {}).keys()); _ae_ok=False
        if _aek:
            _msd = model.action_expert.state_dict(); _k0=_aek[0]
            _ae_ok = _k0 in _msd and bool(_t.allclose(_msd[_k0].detach().float().cpu(), sd["action_expert"][_k0].float(), atol=1e-4))
        _pk = list(sd.get("proprio", {}).keys()); _pp_ok=False
        if _pk and getattr(model,"proprio_encoder",None) is not None:
            _pp_ok = bool(_t.allclose(model.proprio_encoder.state_dict()[_pk[0]].detach().float().cpu(), sd["proprio"][_pk[0]].float(), atol=1e-4))
        print(f"[LoRA-LOAD2] demb_after_copy={_da:.3f}  action_expert_match={_ae_ok}  proprio_match={_pp_ok}", flush=True)
    except Exception as _e:
        print(f"[LoRA-LOAD2] verify err: {_e}", flush=True)
    logger.info("[LoRA] loaded adapter+extras from %s", path)
    return model
