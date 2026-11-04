import os
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from geoalign_wam.utils.logging_config import get_logger
from geoalign_wam.checkpoint_formats import is_lora_checkpoint

from .action_dit import ActionDiT
from .action_from_4d import ActionFrom4DHead
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


class GeoAlignWAM(torch.nn.Module):
    """MoT world model with video/action experts."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        pm_latent_mean: Optional[float] = None,
        pm_latent_std: Optional[float] = None,
        pm_latent_norm_enabled: bool = False,
        loss_lambda_align: float = 0.0,
        align_detach_4d: bool = True,
        align_head_config: Optional[dict] = None,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        # Keep trainer compatibility: optimizer and freeze logic use `model.dit`.
        self.dit = self.mot

        self.vae = vae
        # 4D dual-stream PM-half latent second-normalization (scalar z-score) constants.
        # None -> renorm disabled (diagnostic-only). Measure on OUR LIBERO PM latents (NOT 4DNeX's).
        if pm_latent_std is not None and not (0.0 < float(pm_latent_std) < float("inf")):
            raise ValueError(f"pm_latent_std must be finite and > 0, got {pm_latent_std}")
        self.pm_latent_norm_enabled = bool(pm_latent_norm_enabled)
        if self.pm_latent_norm_enabled and (pm_latent_mean is None or pm_latent_std is None):
            raise ValueError(
                "pm_latent_norm_enabled=True requires both pm_latent_mean and pm_latent_std "
                "(fail-fast; no silent fallback to unified VAE stats)"
            )
        self.pm_latent_mean = None if pm_latent_mean is None else float(pm_latent_mean)
        self.pm_latent_std = None if pm_latent_std is None else float(pm_latent_std)
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        # Optional aliases for consistency with Wan22Core naming.
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)

        # Scheme-C alignment: predicted clean 4D latent -> action-flow velocity (training aux).
        # Head is registered ONLY when enabled so the baseline state_dict stays byte-identical
        # (same convention as demb: missing key == intentionally absent).
        self.loss_lambda_align = float(loss_lambda_align)
        self.align_detach_4d = bool(align_detach_4d)
        self.action_from_4d_head = None
        if self.loss_lambda_align > 0.0:
            if align_head_config is None:
                raise ValueError(
                    "loss_lambda_align > 0 requires `align_head_config` "
                    "(fail-fast; no silent default head)"
                )
            self.action_from_4d_head = ActionFrom4DHead(**align_head_config).to(torch_dtype)

        self.to(self.device)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        pm_latent_mean: Optional[float] = None,
        pm_latent_std: Optional[float] = None,
        pm_latent_norm_enabled: bool = False,
        loss_lambda_align: float = 0.0,
        align_detach_4d: bool = True,
        align_head_config: Optional[dict] = None,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for GeoAlignWAM.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for GeoAlignWAM.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            pm_latent_mean=pm_latent_mean,
            pm_latent_std=pm_latent_std,
            pm_latent_norm_enabled=pm_latent_norm_enabled,
            loss_lambda_align=loss_lambda_align,
            align_detach_4d=align_detach_4d,
            align_head_config=align_head_config,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # FIXME: original implementation's zero padding is visible in cross-attn.
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype) # [B, 1, D]
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        # 4D dual-stream: encode RGB-half (left) and PM-half (right) SEPARATELY then concat latents
        # along width -> removes the RGB|PM domain seam that single-encoding the full 896 pixel image
        # creates (matches 4DNeX encoded_video/encoded_pm separate encoding). 2D path falls through.
        if getattr(self.video_expert, "dual_stream", False) and video_tensor.shape[-1] % 2 == 0:
            half_w = video_tensor.shape[-1] // 2
            if half_w % 16 != 0:
                raise ValueError(
                    f"dual_stream half-width {half_w} (full {video_tensor.shape[-1]}) must be "
                    "divisible by 16 so separate-encode latent width == single-encode width"
                )
            rgb_v = video_tensor[..., :half_w].contiguous()
            pm_v = video_tensor[..., half_w:].contiguous()
            z_rgb = self.vae.encode(
                rgb_v, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
            )
            z_pm = self.vae.encode(
                pm_v, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
            )
            # PM-half latent SECOND normalization (scalar z-score, on top of VAE self.scale).
            # 4DNeX/Kinema4D do this on encoded_pm; constants measured on OUR data. Unset -> diagnostic.
            if self.pm_latent_norm_enabled:                       # fail-fast: __init__ guaranteed mean/std set
                z_pm = (z_pm - self.pm_latent_mean) / self.pm_latent_std
            elif os.environ.get("PM_LATENT_STAT") == "1" and not getattr(self, "_pm_stat_warned", False):
                self._pm_stat_warned = True                           # explicit measure mode only (not default-silent)
                print(
                    "[GeoAlign-WAM][pm-latent-stat] dual_stream PM-half latent (pre-renorm): "
                    f"mean={float(z_pm.float().mean()):.4f} std={float(z_pm.float().std()):.4f} "
                    "-> set pm_latent_mean/std + pm_latent_norm_enabled=true to enable PM renorm"
                )
            return torch.cat([z_rgb, z_pm], dim=-1)
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        # Accepts [3,H,W], [1,3,H,W] (single, original) OR [N,3,H,W] (batched, additive for
        # vectorized eval). Every op below broadcasts over the leading batch dim N; for N==1 the
        # result is byte-identical to the original single-image path.
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [N,3,H,W], [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        # 4D dual-stream: route through the SAME encode as training (_encode_video_latents:
        # split RGB|PM halves, encode SEPARATELY, PM-half renorm) so the conditioning first-frame
        # latent matches training exactly (no RGB|PM seam, PM renormed). 2D path below.
        if getattr(self.video_expert, "dual_stream", False) and input_image.shape[-1] % 2 == 0:
            video = input_image.to(device=self.device).unsqueeze(2)  # [N,3,H,W] -> [N,3,1,H,W]
            return self._encode_video_latents(video, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        # 2D path: vae.encode iterates the list and stacks -> [N, z_dim, 1, h, w]. Passing the full
        # N-element list (instead of a single image) keeps each sample's encode independent and
        # numerically identical to encoding it alone (VideoVAE_.encode clear_cache()es per call).
        images = input_image.to(device=self.device)
        image_list = [images[i].unsqueeze(1) for i in range(images.shape[0])]  # each [3,1,H,W]
        z = self.vae.encode(image_list, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = torch.stack(z, dim=0)
        return z  # [N, z_dim, 1, h, w]

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        # Inverse of the PM-half second-normalization before decode (decoder expects VAE-space latents).
        # PRECONDITION: in dual_stream mode every latent passed here comes from our dual-stream encode
        # (PM-half renormed); do NOT decode foreign even-width latents through this path.
        if (
            getattr(self.video_expert, "dual_stream", False)
            and latents.shape[-1] % 2 == 0
            and self.pm_latent_norm_enabled
        ):
            latents = latents.clone()
            _half_w = latents.shape[-1] // 2
            latents[..., _half_w:] = latents[..., _half_w:] * self.pm_latent_std + self.pm_latent_mean
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "GeoAlignWAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for GeoAlignWAM training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )
        
        _lcd = os.environ.get("LATENT_CACHE_DIR")
        if _lcd and ("idx" in sample):
            _ids = sample["idx"]
            _ids = _ids.tolist() if torch.is_tensor(_ids) else list(_ids)
            _ls = [torch.load(os.path.join(_lcd, "%03d" % (int(_ix) // 1000), "%07d.pt" % int(_ix)), map_location="cpu") for _ix in _ids]
            input_latents = torch.stack(_ls).to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            # Shape guard: cached latents are loaded by idx only -- a cache built for a different
            # data config (e.g. 1-view 448w vs 2-cam 896w) would otherwise train silently wrong.
            _exp_h, _exp_w = height // 16, width // 16
            if input_latents.shape[-2] != _exp_h or input_latents.shape[-1] != _exp_w:
                raise ValueError(
                    f"LATENT_CACHE_DIR={_lcd} latents {tuple(input_latents.shape[-2:])} do not match "
                    f"video {height}x{width} (expected latent {_exp_h}x{_exp_w}) -- wrong cache for this data config."
                )
        else:
            input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :] # [B, D]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        video_view_slices = sample.get("video_view_slices", None)
        if video_view_slices is not None:
            if video_view_slices.ndim == 3:
                video_view_slices = video_view_slices[0]
            if video_view_slices.ndim != 2 or video_view_slices.shape[-1] != 4:
                raise ValueError(
                    "`sample['video_view_slices']` must be [V,4] or [B,V,4], "
                    f"got {tuple(video_view_slices.shape)}"
                )
            video_view_slices = video_view_slices.to(device=self.device, dtype=torch.long, non_blocking=True)

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
            "video_hw": (int(height), int(width)),
            "video_view_slices": video_view_slices,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        # action -> first-frame video only
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mask[video_seq_len:, :first_frame_tokens] = True
        return mask

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "action": action_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        # Scheme-C alignment: reconstruct the predicted clean 4D latent from the flow
        # prediction BEFORE the fuse slicing below.
        # x_tau = (1-sigma)*x0 + sigma*eps and v = eps - x0  =>  x0_hat = x_tau - sigma*v_hat.
        align_obs_latent = None
        align_future_latent = None
        if self.action_from_4d_head is not None:
            sigma_video = (
                timestep_video.to(latents.dtype)
                / float(self.train_video_scheduler.num_train_timesteps)
            ).view(-1, 1, 1, 1, 1)
            z4d_pred = latents - sigma_video * pred_video
            # Future frames only; the clean GT first frame is the current observation o_t
            # (it is already the conditioning input, so feeding it is leakage-free).
            align_future_latent = z4d_pred[:, :, 1:]
            align_obs_latent = input_latents[:, :, 0:1].detach()
            if self.align_detach_4d:
                # Stage 1 diagnostic: train the head only, no gradient into the video branch.
                align_future_latent = align_future_latent.detach()

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()
        # B3: per-domain (RGB/PM) video-loss monitoring (split latent width before reduction). monitoring only.
        _vid_extra = {}
        if getattr(self.video_expert, "dual_stream", False) and pred_video.shape[4] % 2 == 0:
            _half = pred_video.shape[4] // 2
            for _tag, _sl in (("rgb", slice(0, _half)), ("pm", slice(_half, None))):
                _lp = self._compute_video_loss_per_sample(
                    pred_video=pred_video[..., _sl], target_video=target_video[..., _sl],
                    image_is_pad=image_is_pad, include_initial_video_step=include_initial_video_step,
                )
                _vid_extra[f"loss_video_{_tag}"] = float((_lp * video_weight).mean().detach().item())
            _slices = inputs.get("video_view_slices", None)
            if _slices is not None:
                _view_names = ["av_y0", "av_y1", "av_y2", "av_y3", "av_y4", "eih"]
                _pix_h, _pix_w = inputs["video_hw"]
                _lat_h, _lat_w = int(pred_video.shape[3]), int(pred_video.shape[4])
                for _i in range(int(_slices.shape[0])):
                    _y0, _y1, _x0, _x1 = [int(v) for v in _slices[_i].detach().cpu().tolist()]
                    _ly0 = max(0, min(_lat_h, round(_y0 * _lat_h / _pix_h)))
                    _ly1 = max(0, min(_lat_h, round(_y1 * _lat_h / _pix_h)))
                    _lx0 = max(0, min(_lat_w, round(_x0 * _lat_w / _pix_w)))
                    _lx1 = max(0, min(_lat_w, round(_x1 * _lat_w / _pix_w)))
                    if _ly1 <= _ly0 or _lx1 <= _lx0:
                        continue
                    _view = _view_names[_i] if _i < len(_view_names) else f"view{_i}"
                    _lp = self._compute_video_loss_per_sample(
                        pred_video=pred_video[:, :, :, _ly0:_ly1, _lx0:_lx1],
                        target_video=target_video[:, :, :, _ly0:_ly1, _lx0:_lx1],
                        image_is_pad=image_is_pad,
                        include_initial_video_step=include_initial_video_step,
                    )
                    _vid_extra[f"video_view_{_view}"] = float((_lp * video_weight).mean().detach().item())

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2) # [B, T]
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        # Scheme-C alignment loss: predict the SAME action-flow velocity target from the
        # predicted clean 4D latent (same noisy_action/timestep as the main action branch,
        # same masking/weighting). No agree loss.
        loss_align = None
        _align_extra = {}
        if self.action_from_4d_head is not None:
            pred_align = self.action_from_4d_head(
                noisy_action=noisy_action,
                timestep=timestep_action,
                obs_latent=align_obs_latent,
                future_latent=align_future_latent,
                context=context,
                context_mask=context_mask,
            )
            align_loss_token = F.mse_loss(
                pred_align.float(), target_action.float(), reduction="none"
            ).mean(dim=2)  # [B, T]
            if action_is_pad is not None:
                _avalid = (~action_is_pad).to(device=align_loss_token.device, dtype=align_loss_token.dtype)
                _avalid_sum = _avalid.sum(dim=1).clamp(min=1.0)
                align_loss_per_sample = (align_loss_token * _avalid).sum(dim=1) / _avalid_sum
            else:
                align_loss_per_sample = align_loss_token.mean(dim=1)
            loss_align = (align_loss_per_sample * action_weight).mean()
            with torch.no_grad():
                _pa = pred_align.float()
                _ta = target_action.float()
                if action_is_pad is not None:
                    # Zero padded steps so they contribute nothing to the cosine
                    # (align_cos is a Stage-1 pass criterion; keep it pad-clean).
                    _pad_mask = (~action_is_pad).to(_pa.dtype).unsqueeze(-1)
                    _pa = _pa * _pad_mask
                    _ta = _ta * _pad_mask
                _align_extra["align_cos"] = float(
                    F.cosine_similarity(_pa.flatten(1), _ta.flatten(1), dim=1).mean().item()
                )
                # sigma_video buckets: lo ~ z0_hat near GT latent, hi ~ fully model-imagined.
                _sig = (
                    timestep_video.float() / float(self.train_video_scheduler.num_train_timesteps)
                ).to(align_loss_per_sample.device)
                # Always emit all bucket keys (NaN when empty): loss_dict keys must be
                # identical across ranks, otherwise the trainer's per-key gather()
                # collectives desynchronize. Trainer nanmean-reduces, so empty-bucket
                # ranks drop out of the average exactly.
                for _tag, _lo, _hi in (("lo", 0.0, 0.33), ("mid", 0.33, 0.66), ("hi", 0.66, 1.01)):
                    _m = (_sig >= _lo) & (_sig < _hi)
                    _align_extra[f"loss_align_sig_{_tag}"] = (
                        float(align_loss_per_sample[_m].mean().item())
                        if bool(_m.any())
                        else float("nan")
                    )

        # per-dim action loss (monitoring only; NOT added to total loss).
        _adim = F.mse_loss(pred_action.float(), target_action.float(), reduction="none")  # [B,T,D]
        if action_is_pad is not None:
            _vw = (~action_is_pad).to(_adim.dtype).unsqueeze(-1)  # [B,T,1]
            _per_dim = (_adim * _vw).sum(dim=(0, 1)) / _vw.sum(dim=(0, 1)).clamp(min=1.0)  # [D]
        else:
            _per_dim = _adim.mean(dim=(0, 1))  # [D]
        _ANAMES = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
        _act_dim_extra = {
            "action_dim_" + (_ANAMES[_i] if _i < len(_ANAMES) else str(_i)): float(_per_dim[_i].detach().item())
            for _i in range(_per_dim.shape[0])
        }
        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
            **_vid_extra,
            **_act_dim_extra,
        }
        if loss_align is not None:
            loss_total = loss_total + self.loss_lambda_align * loss_align
            loss_dict["loss_align"] = self.loss_lambda_align * float(loss_align.detach().item())
            loss_dict.update(_align_extra)
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        timestep_video = torch.zeros_like(timestep_action, dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None, # NOTE: this is gt action for conditioning videos, not for action expert
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
        return_align_action: bool = False,
    ) -> dict[str, Any]:
        self.eval()
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
            )["action"]
        
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:
                # NOTE: This enforces action condition to have the same shape as action horizon to predict, which may be unnecessary
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_video_posi, pred_action_posi = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
            )
            pred_video = pred_video_posi
            pred_action = pred_action_posi

            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        # Arm-3 (Scheme-C align head): imagined clean 4D latent -> ActionFrom4DHead flow ODE.
        # Placed after the joint loop so `action_out` (arm-1) is byte-identical to the
        # no-align path; `latents_video` is clean here (final scheduler.step + first-frame
        # re-pin above): frame 0 == clean o_t, frames 1: == imagined future.
        align_action_out = None
        if return_align_action and self.action_from_4d_head is not None:
            align_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
            latents_align = torch.randn(
                (1, action_horizon, latents_action.shape[-1]),
                generator=align_generator,
                device=rand_device,
                dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
            # clone: mechanically guarantee the head cannot mutate the latents that
            # _decode_latents consumes below (head forward is functional, this enforces it).
            align_obs_latent = first_frame_latents.clone()
            align_future_latent = latents_video[:, :, 1:].clone()
            for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
                timestep_align = step_t_action.unsqueeze(0).to(dtype=latents_align.dtype, device=self.device)
                pred_align = self.action_from_4d_head(
                    noisy_action=latents_align,
                    timestep=timestep_align,
                    obs_latent=align_obs_latent,
                    future_latent=align_future_latent,
                    context=context,
                    context_mask=context_mask,
                )
                latents_align = self.infer_action_scheduler.step(pred_align, step_delta_action, latents_align)
            align_action_out = latents_align[0].detach().to(device="cpu", dtype=torch.float32)

        out = {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": action_out,
        }
        if align_action_out is not None:
            out["align_action"] = align_action_out
        return out

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        self.eval()
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=latents_action.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_action_posi = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            pred_action = pred_action_posi

            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        return {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }

    @torch.no_grad()
    def infer_action_batch(
        self,
        prompts: Optional[Sequence[str]],
        input_images: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        """Batched (multi-env) counterpart of `infer_action`.

        Drives N independent samples through ONE forward of the (shared) model so a sim-bound
        eval can run N LIBERO envs against a single loaded model with batched inference.

        Args mirror `infer_action`, batched on the leading dim N:
          - prompts: list[str] of length N (mutually exclusive with context/context_mask).
          - input_images: Tensor[N,3,H,W] (or [3,H,W]/[1,3,H,W], promoted to N=1).
          - proprio: Tensor[N, Dp] or None.
          - context/context_mask: Tensor[N,L,D]/[N,L] (precomputed-prompt path).
        Returns {"action": Tensor[N, action_horizon, action_dim]} on CPU/float32.

        Numerics are intended to match running `infer_action` N times (same `seed` for every
        sample) row-for-row: the per-sample action noise is generated ONCE from `seed` and
        broadcast across the batch, exactly as each single-env call would draw it. Every model
        op below already broadcasts over the batch dim (verified against pre_dit/MoT/scheduler).
        """
        self.eval()
        # CFG is not supported in the batched path (the single-env infer_action also ignores it
        # for the action branch). Fail loudly rather than silently dropping a requested CFG.
        if float(text_cfg_scale) != 1.0:
            raise NotImplementedError(
                "infer_action_batch only supports text_cfg_scale == 1.0 (no CFG); "
                f"got {text_cfg_scale}."
            )
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action_batch` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_images.ndim == 3:
            input_images = input_images.unsqueeze(0)
        if input_images.ndim != 4 or input_images.shape[1] != 3:
            raise ValueError(
                f"`input_images` must have shape [N,3,H,W] or [3,H,W], got {tuple(input_images.shape)}"
            )
        batch_size = int(input_images.shape[0])
        _, _, height, width = input_images.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_images` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 2:
                raise ValueError(f"`proprio` must be [N, D] or [D], got shape {tuple(proprio.shape)}")
            if proprio.shape[0] != batch_size:
                raise ValueError(
                    f"`proprio` batch dim {proprio.shape[0]} must match input batch {batch_size}."
                )
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        # Action noise.
        #  - seed set (the eval path; cfg.seed=42): single-env gives EVERY env the SAME fixed-seed
        #    draw, so reproduce that by drawing one [1,T,D] sample and broadcasting to N
        #    (row-for-row identical to N single-env calls).
        #  - seed None: single-env would draw INDEPENDENT noise per env, so draw [N,T,D] directly.
        if seed is None:
            latents_action = torch.randn(
                (batch_size, action_horizon, self.action_expert.action_dim),
                device=rand_device,
                dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
        else:
            generator = torch.Generator(device=rand_device).manual_seed(seed)
            latents_action_1 = torch.randn(
                (1, action_horizon, self.action_expert.action_dim),
                generator=generator,
                device=rand_device,
                dtype=torch.float32,
            )
            latents_action = (
                latents_action_1.expand(batch_size, -1, -1).contiguous().to(device=self.device, dtype=self.torch_dtype)
            )

        input_images = input_images.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_images, tiled=tiled)
        if first_frame_latents.shape[0] != batch_size:
            raise ValueError(
                "First-frame latent batch mismatch: "
                f"got {first_frame_latents.shape[0]} vs expected {batch_size}."
            )
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompts is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompts` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompts` or both `context/context_mask` must be provided.")

        if use_prompt:
            if isinstance(prompts, str):
                raise ValueError("`prompts` must be a sequence of str (length N), not a single str.")
            prompts = list(prompts)
            if len(prompts) != batch_size:
                raise ValueError(
                    f"`prompts` length {len(prompts)} must match input batch {batch_size}."
                )
            context, context_mask = self.encode_prompt(prompts)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [N,L,D]/[N,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            if context.shape[0] != batch_size or context_mask.shape[0] != batch_size:
                raise ValueError(
                    "`context/context_mask` batch dim must match input batch "
                    f"{batch_size}, got {context.shape[0]} and {context_mask.shape[0]}."
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        # Video prefill (shared for all action denoise steps). timestep is zeros of length N so the
        # video expert's seperated-timestep path (timestep.view(batch_size,1,1)) gets per-sample t=0.
        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=latents_action.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            # timestep length 1 is broadcast to batch_size inside ActionDiT.pre_dit (eval mode);
            # the shared scalar timestep matches what each single-env call passes per step.
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_action_posi = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            pred_action = pred_action_posi

            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        return {
            "action": latents_action.detach().to(device="cpu", dtype=torch.float32),
        }

    @torch.no_grad()
    def infer_joint_batch(
        self,
        prompts: Optional[Sequence[str]],
        input_images: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,  # gt action for video conditioning (batched [N,T,a_dim]); None in closed-loop eval
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        """Batched (multi-env) counterpart of `infer_joint`.

        Runs the JOINT video+action denoise loop (`_predict_joint_noise`) for N samples through ONE
        forward per step (the `infer_action_batch` batching idioms), then decodes each sample's video.
        Returns {"video": list[list[PIL.Image]] of length N, "action": Tensor[N, action_horizon, a_dim] cpu}.

        Numerics are intended to match running `infer_joint` N times row-for-row (same `seed` broadcast).
        Video decode is per-sample because `_decode_latents` assumes batch==1 (squeeze(0)+time-iterate).
        """
        self.eval()
        if float(text_cfg_scale) != 1.0:
            raise NotImplementedError(
                f"infer_joint_batch only supports text_cfg_scale == 1.0 (no CFG); got {text_cfg_scale}."
            )
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_joint_batch` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_images.ndim == 3:
            input_images = input_images.unsqueeze(0)
        if input_images.ndim != 4 or input_images.shape[1] != 3:
            raise ValueError(
                f"`input_images` must have shape [N,3,H,W] or [3,H,W], got {tuple(input_images.shape)}"
            )
        batch_size = int(input_images.shape[0])
        _, _, height, width = input_images.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_images` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}")

        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != batch_size or action.shape[1] != action_horizon:
                raise ValueError(
                    f"`action` must be [N,{action_horizon},a_dim] (N={batch_size}), got {tuple(action.shape)}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 2 or proprio.shape[0] != batch_size:
                raise ValueError(f"`proprio` must be [N,{self.proprio_dim}] (N={batch_size}), got {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        # Noise: seed set -> draw one [1,...] sample and broadcast to N (row-for-row == N single calls);
        # seed None -> draw [N,...] independent. (Same convention as infer_action_batch.)
        if seed is None:
            latents_video = torch.randn(
                (batch_size, self.vae.model.z_dim, latent_t, latent_h, latent_w),
                device=rand_device, dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
            latents_action = torch.randn(
                (batch_size, action_horizon, self.action_expert.action_dim),
                device=rand_device, dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
        else:
            video_generator = torch.Generator(device=rand_device).manual_seed(seed)
            action_generator = torch.Generator(device=rand_device).manual_seed(seed)
            latents_video_1 = torch.randn(
                (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
                generator=video_generator, device=rand_device, dtype=torch.float32,
            )
            latents_action_1 = torch.randn(
                (1, action_horizon, self.action_expert.action_dim),
                generator=action_generator, device=rand_device, dtype=torch.float32,
            )
            latents_video = latents_video_1.expand(batch_size, -1, -1, -1, -1).contiguous().to(
                device=self.device, dtype=self.torch_dtype)
            latents_action = latents_action_1.expand(batch_size, -1, -1).contiguous().to(
                device=self.device, dtype=self.torch_dtype)

        input_images = input_images.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_images, tiled=tiled)
        if first_frame_latents.shape[0] != batch_size:
            raise ValueError(
                f"First-frame latent batch mismatch: got {first_frame_latents.shape[0]} vs expected {batch_size}."
            )
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompts is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompts` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompts` or both `context/context_mask` must be provided.")
        if use_prompt:
            if isinstance(prompts, str):
                raise ValueError("`prompts` must be a sequence of str (length N), not a single str.")
            prompts = list(prompts)
            if len(prompts) != batch_size:
                raise ValueError(f"`prompts` length {len(prompts)} must match input batch {batch_size}.")
            context, context_mask = self.encode_prompt(prompts)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [N,L,D]/[N,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            if context.shape[0] != batch_size or context_mask.shape[0] != batch_size:
                raise ValueError(
                    f"`context/context_mask` batch dim must match input batch {batch_size}, "
                    f"got {context.shape[0]} and {context_mask.shape[0]}."
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context, context_mask=context_mask, proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps, device=self.device, dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps, device=self.device, dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_video, infer_deltas_video, infer_timesteps_action, infer_deltas_action,
        ):
            # video timestep must be length-N (video_expert.pre_dit does timestep.view(N,1,1)); action
            # timestep length-1 broadcasts inside ActionDiT.pre_dit (== infer_action_batch convention).
            timestep_video = step_t_video.to(dtype=latents_video.dtype, device=self.device).reshape(1).expand(batch_size).contiguous()
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
            pred_video, pred_action = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
            )
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        # Per-sample decode (the [N,...] joint decode path; _decode_latents assumes batch==1).
        videos = [self._decode_latents(latents_video[i : i + 1], tiled=tiled) for i in range(batch_size)]
        return {
            "video": videos,
            "action": latents_action.detach().to(device="cpu", dtype=torch.float32),
        }

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        return_align_action: bool = False,
    ):
        # Forward the align kwarg only when requested: subclass infer_joint overrides
        # (geoalign_wam_joint / geoalign_wam_idm) keep their old signatures and must never see it.
        extra_kwargs = {"return_align_action": True} if return_align_action else {}
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            **extra_kwargs,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if self.action_from_4d_head is not None:
            payload["action_from_4d_head"] = self.action_from_4d_head.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        if is_lora_checkpoint(payload):
            # LoRA weights checkpoint (.lora.pt): route to lora_utils so resume/inference
            # from a LoRA run works (adapter + demb + action expert + proprio + align head).
            from geoalign_wam import lora_utils
            lora_utils.load_lora_checkpoint(self, path)
            return payload
        if "mot" in payload:
            self.mot.load_state_dict(payload["mot"], strict=False)
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            else:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params.")
        elif "proprio_encoder" in payload:
            logger.warning("Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring.")

        if self.action_from_4d_head is not None:
            if "action_from_4d_head" in payload:
                self.action_from_4d_head.load_state_dict(payload["action_from_4d_head"], strict=True)
            else:
                logger.warning(
                    "Checkpoint has no `action_from_4d_head` weights; keeping current (fresh) head params."
                )
        elif "action_from_4d_head" in payload:
            logger.warning(
                "Checkpoint contains `action_from_4d_head` weights but align head is disabled; ignoring."
            )

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
