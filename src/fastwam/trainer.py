import logging
import json
import inspect
import os
import re
import shutil
from math import ceil
from pathlib import Path
import time

import numpy as np
import torch
import bitsandbytes
from accelerate import Accelerator
from omegaconf import DictConfig
from PIL import Image
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from . import lora_utils
from .utils.fs import ensure_dir
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = get_logger(__name__)


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        
        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )
        
        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            self.accelerator.state.deepspeed_plugin.deepspeed_config.get("zero_optimization", {}).get("stage", "unknown"),
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # This keeps DiT (+ optional proprio encoder) as trainable when ZeRO builds optimizer state.
        self._lora_enabled = bool(self.cfg.get("lora", None)) and bool(self.cfg.lora.get("enabled", False))
        if self._lora_enabled:
            # lora_utils covers `action_from_4d_head` (train-mode/params/save/load), same as action_expert.
            lora_utils.inject_lora(self.model, self.cfg.lora)
            trainable_params = lora_utils.lora_trainable_params(self.model)
            _ntr, _nall = lora_utils.lora_trainable_report(self.model)
            logger.info("[LoRA] trainable=%.2fM / total=%.2fM (%.3f%%)", _ntr/1e6, _nall/1e6, 100.0*_ntr/max(_nall, 1))
        else:
            self._apply_dit_only_train_mode(self.model)
            trainable_params = list(self.model.dit.parameters())
            proprio_encoder = getattr(self.model, "proprio_encoder", None)
            if proprio_encoder is not None:
                trainable_params.extend(list(proprio_encoder.parameters()))
            align_head = getattr(self.model, "action_from_4d_head", None)
            if align_head is not None:
                trainable_params.extend(list(align_head.parameters()))
        self.optimizer = bitsandbytes.optim.AdamW8bit(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )
        
        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps = int(total_train_steps * 0.05)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
            settings=wandb.Settings(x_disable_stats=True),  # no System auto-metrics (we log gpu_mem_gb ourselves)
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )
    
    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info("Loading weight checkpoint only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(str(resume_path), optimizer=None)
        logger.warning("Loaded .pt weights only; optimizer/scheduler/step were not restored under ZeRO2.")

    def _set_dit_only_train_mode(self):
        # Match DiffSynth's freeze_except("dit"): only DiT stays trainable/in-train-mode.
        logger.info("Setting DiT to train mode and freezing other model components.")
        model = self.accelerator.unwrap_model(self.model)
        if getattr(self, "_lora_enabled", False):
            lora_utils.set_lora_train_mode(model)
        else:
            self._apply_dit_only_train_mode(model)

    @staticmethod
    def _apply_dit_only_train_mode(model):
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.train()
            proprio_encoder.requires_grad_(True)
        align_head = getattr(model, "action_from_4d_head", None)
        if align_head is not None:
            align_head.train()
            align_head.requires_grad_(True)

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)
        video_view_slices = sample.get("video_view_slices", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}")
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}")

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}")
        
        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}")
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must both exist in eval sample.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )

        if video_view_slices is not None:
            if not isinstance(video_view_slices, torch.Tensor):
                video_view_slices = torch.as_tensor(video_view_slices, dtype=torch.long)
            if video_view_slices.ndim == 3:
                video_view_slices = video_view_slices[0]
            if video_view_slices.ndim != 2 or video_view_slices.shape[-1] != 4:
                raise ValueError(
                    "`sample['video_view_slices']` must be [V,4] or [B,V,4], "
                    f"got {tuple(video_view_slices.shape)}"
                )

        return {
            "video": video,
            "prompt": prompt,
            "action": action,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "action_horizon": action_horizon,
            "video_view_slices": video_view_slices,
        }

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        was_dit_training = model.dit.training
        model.eval()

        _sdir = os.path.join(self.eval_dir, "step_%06d" % self.global_step,
                             "rank_%03d" % self.accelerator.process_index)
        ensure_dir(_sdir)

        # eval_index = (self.global_step + self.accelerator.process_index) % len(self.val_dataset)
        rng = torch.Generator(device="cpu").manual_seed(self.global_step + self.accelerator.process_index)
        eval_index = torch.randint(0, len(self.val_dataset), (1,), generator=rng).item()
        sample = self._to_batched_eval_sample(self.val_dataset[eval_index])

        # 1. training loss
        with self.accelerator.autocast():
            val_loss, _ = model.training_loss(sample)
            val_loss = val_loss.float().item()
        
        prompt = sample["prompt"][0]
        video0 = sample["video"][0] # Tensor [3, T, H, W] in (-1, 1)
        action = sample["action"][0] if "action" in sample and sample["action"] is not None else None
        proprio = sample["proprio"][0, 0] if "proprio" in sample and sample["proprio"] is not None else None # from [1, T, d] to [d]
        input_image = video0[:, 0].unsqueeze(0)
        _, num_frames, _, _ = video0.shape

        # 2. inference and video saving
        infer_kwargs = {
            "input_image": input_image,
            "num_frames": num_frames,
            "action": action,
            "action_horizon": sample['action_horizon'],
            "proprio": proprio,
            "text_cfg_scale": 1.0,
            "action_cfg_scale": 1.0,
            "num_inference_steps": self.eval_num_inference_steps,
            "seed": 42,
            "tiled": False,
        }
        # Scheme-C arm-3 open-loop eval: pass the kwarg ONLY when the align head exists,
        # so models without it (baselines, subclasses with old infer_joint signatures)
        # never see an unknown kwarg and stay byte-identical to the pre-align behavior.
        if getattr(model, "action_from_4d_head", None) is not None:
            infer_kwargs["return_align_action"] = True
        if sample["context"] is not None:
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = sample["context"][0]
            infer_kwargs["context_mask"] = sample["context_mask"][0]
        else:
            infer_kwargs["prompt"] = prompt

        pred = model.infer(
            **infer_kwargs,
        )
        
        pred_video = pred["video"]
        pred_action = pred.get("action", None)
        pred_align_action = pred.get("align_action", None)

        # 3. inference metrics against GT video
        pred_video_tensor = pil_frames_to_video_tensor(pred_video)
        gt_video_tensor = ((video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()

        assert pred_video_tensor.shape == gt_video_tensor.shape, (
            "Eval infer prediction/GT shape mismatch: "
            f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        # RGB-only metrics: dual-stream is [RGB_av|RGB_eih | PM_av|PM_eih]; score RGB (left half) only.
        _Whm = pred_video_tensor.shape[-1] // 2
        _pred_rgb = pred_video_tensor[..., :_Whm]
        _gt_rgb = gt_video_tensor[..., :_Whm]
        psnr_rollout_vs_gt = video_psnr(pred=_pred_rgb, target=_gt_rgb)
        ssim_rollout_vs_gt = video_ssim(pred=_pred_rgb, target=_gt_rgb)

        action_l1 = None
        action_l2 = None
        align_action_l1 = None
        align_action_l2 = None
        if action is not None and pred_action is not None:
            if sample["proprio"] is None:
                raise ValueError("Eval sample must contain `proprio` for action denormalization.")
            proprio = sample["proprio"].detach().to(device="cpu", dtype=torch.float32)
            
            processor = self.val_dataset.lerobot_dataset.processor

            denorm_actions = {}
            action_meta = processor.shape_meta["action"]
            state_meta = processor.shape_meta["state"]
            _action_pairs = [("pred", pred_action), ("gt", action)]
            if pred_align_action is not None:
                _action_pairs.append(("align", pred_align_action))
            for action_name, raw_action in _action_pairs:
                if not isinstance(raw_action, torch.Tensor):
                    raise TypeError(f"{action_name} action must be a torch.Tensor, got {type(raw_action)}")
                if raw_action.ndim == 2:
                    action_btd = raw_action.unsqueeze(0)
                elif raw_action.ndim == 3 and raw_action.shape[0] == 1:
                    action_btd = raw_action
                else:
                    raise ValueError(
                        f"{action_name} action must have shape [T, D] or [1, T, D], got {tuple(raw_action.shape)}"
                    )
                action_btd = action_btd.detach().to(device="cpu", dtype=torch.float32)

                batch = {
                    "action": action_btd,
                    "state": proprio,
                }
                batch = processor.action_state_merger.backward(batch)
                batch = processor.normalizer.backward(batch)
                merged_batch = {
                    "action": {meta["key"]: batch["action"][meta["key"]].squeeze(0) for meta in action_meta},
                    "state": {meta["key"]: batch["state"][meta["key"]].squeeze(0) for meta in state_meta},
                }
                merged_batch = processor.action_state_merger.forward(merged_batch)
                denorm_action = merged_batch["action"].unsqueeze(0)
                if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                    raise ValueError(
                        f"Denormalized {action_name} action must have shape [1, T, D], got {tuple(denorm_action.shape)}"
                    )
                denorm_actions[action_name] = denorm_action

            pred_action_denorm = denorm_actions["pred"]
            gt_action_denorm = denorm_actions["gt"]

            if pred_action_denorm.shape != gt_action_denorm.shape:
                raise ValueError(
                    "Predicted action/GT action shape mismatch after denormalization: "
                    f"pred={tuple(pred_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                )
            action_diff = pred_action_denorm - gt_action_denorm
            action_l1 = action_diff.abs().mean().item()
            action_l2 = action_diff.pow(2).mean().item()

            if "align" in denorm_actions:
                align_action_denorm = denorm_actions["align"]
                if align_action_denorm.shape != gt_action_denorm.shape:
                    raise ValueError(
                        "Align action/GT action shape mismatch after denormalization: "
                        f"align={tuple(align_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                    )
                _align_diff = align_action_denorm - gt_action_denorm
                align_action_l1 = _align_diff.abs().mean().item()
                align_action_l2 = _align_diff.pow(2).mean().item()

            # action_compare: per-dim pred-vs-GT plot (fixed axis), per-rank like the eval video
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as _plt
                _pred = pred_action_denorm.squeeze(0).detach().cpu().float().numpy()
                _gt = gt_action_denorm.squeeze(0).detach().cpu().float().numpy()
                _align = (
                    denorm_actions["align"].squeeze(0).detach().cpu().float().numpy()
                    if "align" in denorm_actions
                    else None
                )
                _T, _D = _pred.shape
                _ALABELS = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
                _ncol = 4
                _nrow = (_D + _ncol - 1) // _ncol
                _fig, _axs = _plt.subplots(_nrow, _ncol, figsize=(3.2 * _ncol, 2.4 * _nrow), squeeze=False)
                for _d in range(_D):
                    _ax = _axs[_d // _ncol][_d % _ncol]
                    _ax.plot(range(_T), _gt[:, _d], "g-", linewidth=2, label="GT")
                    _ax.plot(range(_T), _pred[:, _d], "r--", linewidth=2, label="pred")
                    if _align is not None:
                        _ax.plot(range(_T), _align[:, _d], "b:", linewidth=2, label="align")
                    _ttl = ("dim %d: %s" % (_d, _ALABELS[_d])) if _d < len(_ALABELS) else ("dim %d" % _d)
                    _ax.set_title(_ttl, fontsize=9)
                    _ax.set_ylim(-1.2, 1.2)
                    _ax.grid(alpha=0.3)
                    if _d == 0:
                        _ax.legend(fontsize=8)
                for _d in range(_D, _nrow * _ncol):
                    _axs[_d // _ncol][_d % _ncol].axis("off")
                _suptitle = "action_compare step %d rank %d  l1=%.4f l2=%.4f" % (
                    self.global_step, self.accelerator.process_index, action_l1, action_l2,
                )
                if align_action_l1 is not None:
                    _suptitle += "  align_l1=%.4f align_l2=%.4f" % (align_action_l1, align_action_l2)
                _fig.suptitle(_suptitle)
                _fig.tight_layout()
                _tag = "step_%06d_rank_%03d" % (self.global_step, self.accelerator.process_index)
                _fig.savefig(os.path.join(_sdir, "action_compare.png"), dpi=100)
                _plt.close(_fig)
                _npz_kwargs = {"pred": _pred, "gt": _gt}
                if _align is not None:
                    _npz_kwargs["align_pred"] = _align
                np.savez(os.path.join(_sdir, "action.npz"), **_npz_kwargs)
            except Exception as _e:
                logger.warning("action_compare plot failed: %s", _e)

        # 4. VAE reconstruction metrics against GT video
        gt_video_batch = video0.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
        vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
        vae_recon_video = model._decode_latents(vae_latents, tiled=False)
        vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)

        assert vae_video_tensor.shape == gt_video_tensor.shape, (
            "Eval VAE reconstruction/GT shape mismatch: "
            f"vae={tuple(vae_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        _vae_rgb = vae_video_tensor[..., :_Whm]
        psnr_decode_vs_gt = video_psnr(pred=_vae_rgb, target=_gt_rgb)
        ssim_decode_vs_gt = video_ssim(pred=_vae_rgb, target=_gt_rgb)

        psnr_rollout_vs_decode = video_psnr(pred=_pred_rgb, target=_vae_rgb)
        ssim_rollout_vs_decode = video_ssim(pred=_pred_rgb, target=_vae_rgb)

        stitched_video_tensor = torch.cat(
            [pred_video_tensor, vae_video_tensor, gt_video_tensor],
            dim=2,
        ).contiguous()
        stitched_frames = []
        for t in range(stitched_video_tensor.shape[1]):
            frame = (stitched_video_tensor[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
            stitched_frames.append(Image.fromarray(frame))

        video_path = os.path.join(_sdir, "combined_pred_vae_gt.mp4")
        save_mp4(stitched_frames, video_path, fps=8)

        # ── per-sample separate dumps: RGB / PM kept as separate files, grouped in one folder ──
        # Dual-stream frame width = [RGB_av|RGB_eih | PM_av|PM_eih]; split at W//2.
        _Wh = pred_video_tensor.shape[-1] // 2

        def _clip_frames(_tens):
            _t = _tens.detach().cpu().float().clamp(0.0, 1.0)
            _out = []
            for _i in range(_t.shape[1]):
                _arr = (_t[:, _i].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
                _out.append(Image.fromarray(_arr))
            return _out

        def _save_grid_png(_frames, _path):
            _n = len(_frames)
            _ncol = int(ceil(_n ** 0.5))
            _nrow = int(ceil(_n / _ncol))
            _arrs = [np.asarray(_f) for _f in _frames]
            _h, _w, _c = _arrs[0].shape
            _canvas = np.zeros((_nrow * _h, _ncol * _w, _c), dtype=np.uint8)
            for _idx, _a in enumerate(_arrs):
                _r, _cc = divmod(_idx, _ncol)
                _canvas[_r * _h:(_r + 1) * _h, _cc * _w:(_cc + 1) * _w] = _a
            Image.fromarray(_canvas).save(_path)

        try:
            _halves = {
                "video_pred": pred_video_tensor[..., :_Wh],
                "video_gt": gt_video_tensor[..., :_Wh],
                "pm_pred": pred_video_tensor[..., _Wh:],
                "pm_gt": gt_video_tensor[..., _Wh:],
            }
            for _name, _t in _halves.items():
                _fr = _clip_frames(_t)
                save_mp4(_fr, os.path.join(_sdir, _name + ".mp4"), fps=8)
                _save_grid_png(_fr, os.path.join(_sdir, _name + "_grid.png"))
        except Exception as _e:
            logger.warning("per-sample RGB/PM dump failed: %s", _e)

        try:
            _view_slices = sample.get("video_view_slices", None)
            if _view_slices is None and pred_video_tensor.shape[-2] % 6 == 0:
                _row_h = pred_video_tensor.shape[-2] // 6
                _view_slices = torch.tensor(
                    [[_r * _row_h, (_r + 1) * _row_h, 0, pred_video_tensor.shape[-1]] for _r in range(6)],
                    dtype=torch.long,
                )
            if _view_slices is not None:
                _views_dir = os.path.join(_sdir, "views")
                ensure_dir(_views_dir)
                _view_names = ["av_y0", "av_y1", "av_y2", "av_y3", "av_y4", "eih"]
                if isinstance(_view_slices, torch.Tensor):
                    _view_slices_list = _view_slices.detach().cpu().long().tolist()
                else:
                    _view_slices_list = [[int(v) for v in _row] for _row in _view_slices]
                _Hf, _Wf = int(pred_video_tensor.shape[-2]), int(pred_video_tensor.shape[-1])
                for _vi, (_y0, _y1, _x0, _x1) in enumerate(_view_slices_list):
                    _y0 = max(0, min(_Hf, int(_y0)))
                    _y1 = max(0, min(_Hf, int(_y1)))
                    _x0 = max(0, min(_Wf, int(_x0)))
                    _x1 = max(0, min(_Wf, int(_x1)))
                    if _y1 <= _y0 or _x1 <= _x0:
                        continue
                    _view = _view_names[_vi] if _vi < len(_view_names) else f"view{_vi}"
                    _pred_view = pred_video_tensor[..., _y0:_y1, _x0:_x1]
                    _vae_view = vae_video_tensor[..., _y0:_y1, _x0:_x1]
                    _gt_view = gt_video_tensor[..., _y0:_y1, _x0:_x1]
                    _stitched_view = torch.cat([_pred_view, _vae_view, _gt_view], dim=2).contiguous()
                    _fr = _clip_frames(_stitched_view)
                    save_mp4(_fr, os.path.join(_views_dir, f"{_view}_pred_vae_gt.mp4"), fps=8)
                    _save_grid_png(_fr, os.path.join(_views_dir, f"{_view}_pred_vae_gt_grid.png"))

                    _split_w = (_x1 - _x0) // 2
                    if _split_w > 0:
                        _view_parts = {
                            f"{_view}_rgb_pred": _pred_view[..., :_split_w],
                            f"{_view}_rgb_gt": _gt_view[..., :_split_w],
                            f"{_view}_pm_pred": _pred_view[..., _split_w:],
                            f"{_view}_pm_gt": _gt_view[..., _split_w:],
                        }
                        for _name, _t in _view_parts.items():
                            _part_frames = _clip_frames(_t)
                            save_mp4(_part_frames, os.path.join(_views_dir, _name + ".mp4"), fps=8)
                            _save_grid_png(_part_frames, os.path.join(_views_dir, _name + "_grid.png"))
        except Exception as _e:
            logger.warning("per-view 5-view dump failed: %s", _e)

        # Column count must be identical on every rank: gate the align columns on head
        # presence (config-global), NOT on per-rank metric availability.
        _has_align_head = getattr(model, "action_from_4d_head", None) is not None
        _metric_values = [
            float(val_loss),
            float(psnr_rollout_vs_gt),
            float(ssim_rollout_vs_gt),
            float(psnr_rollout_vs_decode),
            float(ssim_rollout_vs_decode),
            float(psnr_decode_vs_gt),
            float(ssim_decode_vs_gt),
            float(action_l2) if action_l2 is not None else -1.0,
            float(action_l1) if action_l1 is not None else -1.0,
        ]
        if _has_align_head:
            _metric_values.extend([
                float(align_action_l2) if align_action_l2 is not None else -1.0,
                float(align_action_l1) if align_action_l1 is not None else -1.0,
            ])
        local_metrics = torch.tensor(
            _metric_values,
            device=self.accelerator.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
        mean_metrics = gathered_metrics[:, :7].mean(dim=0)

        def _valid_col_mean(col: int):
            # -1.0 is the "metric missing on this rank" sentinel; average valid ranks only.
            _vals = gathered_metrics[:, col]
            _mask = _vals >= 0.0
            return _vals[_mask].mean().item() if bool(_mask.any()) else None

        action_l2_mean = _valid_col_mean(7)
        action_l1_mean = _valid_col_mean(8)
        align_action_l2_mean = _valid_col_mean(9) if _has_align_head else None
        align_action_l1_mean = _valid_col_mean(10) if _has_align_head else None

        if was_dit_training:
            self._set_dit_only_train_mode()

        result = {
            "val_loss": float(mean_metrics[0].item()),
            "psnr_rg": float(mean_metrics[1].item()),
            "ssim_rg": float(mean_metrics[2].item()),
            "psnr_rd": float(mean_metrics[3].item()),
            "ssim_rd": float(mean_metrics[4].item()),
            "psnr_dg": float(mean_metrics[5].item()),
            "ssim_dg": float(mean_metrics[6].item()),
            "video_path": video_path,
        }
        if action_l2_mean is not None:
            result["action_l2"] = float(action_l2_mean)
        if action_l1_mean is not None:
            result["action_l1"] = float(action_l1_mean)
        if align_action_l2_mean is not None:
            result["align_action_l2"] = float(align_action_l2_mean)
        if align_action_l1_mean is not None:
            result["align_action_l1"] = float(align_action_l1_mean)
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        if getattr(self, "_lora_enabled", False):
            ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.lora.pt")
            lora_utils.save_lora_checkpoint(model, ckpt_path)
            return ckpt_path
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"

        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        state_path = os.path.join(self.state_dir, step_tag)
        ensure_dir(state_path)
        self.accelerator.save_state(output_dir=state_path)
        if self.accelerator.is_main_process:
            self._save_trainer_state(state_path)
            # Disk guard: with DS CPU-offload a full state dir holds fp32 master weights +
            # Adam moments (~10x the bf16 weights ckpt). Keep only the newest N state dirs
            # (delete AFTER the new save completes, so a resumable state always exists).
            keep_last = int(self.cfg.get("state_keep_last", 1))
            if keep_last > 0:
                state_dirs = sorted(
                    d for d in os.listdir(self.state_dir)
                    if d.startswith("step_") and os.path.isdir(os.path.join(self.state_dir, d))
                )
                for stale in state_dirs[:-keep_last]:
                    shutil.rmtree(os.path.join(self.state_dir, stale), ignore_errors=True)
        self.accelerator.wait_for_everyone()

        return {"weights_path": ckpt_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        self.accelerator.load_state(input_dir=state_dir)
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Loaded accelerate training state from %s at step=%d", state_dir, self.global_step)
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                train_model = self.model if hasattr(self.model, "training_loss") else self.accelerator.unwrap_model(self.model)

                with self.accelerator.autocast():
                    loss, loss_dict = train_model.training_loss(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_loss_metrics = {}
                    for key, value in loss_dict.items():
                        metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
                        # nanmean: NaN marks "no data on this rank" (e.g. empty sigma bucket);
                        # identical to mean() when all ranks report finite values.
                        global_loss_metrics[key] = float(
                            torch.nanmean(self.accelerator.gather(metric_tensor)).item()
                        )
                    grad_norm_tensor = torch.tensor(grad_norm, device=loss.device, dtype=torch.float32)
                    global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())

                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join([
                                f"{k}={v:.4f}"
                                for k, v in sorted(global_loss_metrics.items())
                                if (
                                    not k.startswith("action_dim_")
                                    and not k.startswith("video_view_")
                                    and k not in {"loss_video_pm", "loss_video_rgb"}
                                )
                            ])
                            description += detail_str + " "
                        description += "lr=%.2e speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            current_lr,
                            steps_per_sec,
                            steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            eta_str,
                        )
                        logger.info(description)

                        _gpu_mem_gb = (
                            torch.cuda.max_memory_reserved() / 1e9
                            if torch.cuda.is_available() else 0.0
                        )
                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            "performance/gpu_mem_gb": _gpu_mem_gb,
                        }
                        # loss_video_pm/rgb are always 1:1 weighted -> log only the combined vision loss.
                        _skip_loss_keys = {"loss_video_pm", "loss_video_rgb"}
                        for key, value in global_loss_metrics.items():
                            if key in _skip_loss_keys:
                                continue
                            if key.startswith("action_dim_"):
                                wandb_payload["action_dim/" + key[len("action_dim_"):]] = value
                            elif key.startswith("video_view_"):
                                wandb_payload["train/video_view/" + key[len("video_view_"):]] = value
                            else:
                                wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f" % (
                                self.global_step,
                                metrics["val_loss"],
                                metrics["psnr_rd"],
                                metrics["ssim_rd"],
                            )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            if "align_action_l2" in metrics:
                                description += " align_action_l2=%.4f" % metrics["align_action_l2"]
                            if "align_action_l1" in metrics:
                                description += " align_action_l1=%.4f" % metrics["align_action_l1"]
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            if "align_action_l2" in metrics:
                                eval_payload["eval/align_action_l2"] = float(metrics["align_action_l2"])
                            if "align_action_l1" in metrics:
                                eval_payload["eval/align_action_l1"] = float(metrics["align_action_l1"])
                            self._wandb_log(eval_payload)

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

        ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )
        
