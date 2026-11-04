"""Scheme-C alignment head: predicted clean 4D latent -> action-flow velocity.

Auxiliary alignment head, also used by optional imagine-then-invert inference.
The head conditions on
(a) the clean first-frame latent (current observation o_t) and (b) the clean
future 4D latent reconstructed from the video expert's flow prediction
(z0_hat = x_tau - sigma * v_hat), and predicts the action flow-matching
velocity target (noise - action) for the same noisy action / timestep used by
the main action expert. The same forward signature is used by the optional ODE inference arm in
GeoAlignWAM.infer_joint(return_align_action=True).
"""

from typing import Optional

import torch
import torch.nn as nn

from .wan_video_dit import sinusoidal_embedding_1d


def _spatial_sincos_2d(d_model: int, height: int, width: int, device, dtype) -> torch.Tensor:
    """[H*W, d_model] 2D sinusoidal PE (half dims for rows, half for cols)."""
    if d_model % 2 != 0:
        raise ValueError(f"`d_model` must be even for 2D sinusoidal PE, got {d_model}")
    half = d_model // 2
    pe_h = sinusoidal_embedding_1d(half, torch.arange(height, device=device, dtype=torch.float32))
    pe_w = sinusoidal_embedding_1d(half, torch.arange(width, device=device, dtype=torch.float32))
    pe = torch.cat(
        [
            pe_h[:, None, :].expand(height, width, half),
            pe_w[None, :, :].expand(height, width, half),
        ],
        dim=-1,
    )
    return pe.reshape(height * width, d_model).to(dtype)


class Pred4DContextEncoder(nn.Module):
    """Compress [obs_latent | future 4D latent] cells into M context tokens.

    Latent cells are tokenized per (frame, h, w) position; RGB/PM halves are
    tagged via a zero-init modality embedding (demb convention: starts inert).
    A small perceiver-style decoder pools everything into `num_latents` tokens
    so the action head's cross-attention cost is independent of video width
    (single-view 448, 2-cam 896, 5-view etc. all work unchanged).
    """

    def __init__(
        self,
        latent_dim: int = 48,
        d_model: int = 1024,
        num_heads: int = 16,
        num_layers: int = 2,
        num_latents: int = 128,
        max_latent_frames: int = 32,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.max_latent_frames = int(max_latent_frames)

        self.in_norm = nn.LayerNorm(latent_dim)
        self.in_proj = nn.Linear(latent_dim, d_model)

        self.frame_embed = nn.Embedding(self.max_latent_frames, d_model)
        nn.init.normal_(self.frame_embed.weight, std=0.02)
        # 0 = RGB half, 1 = PM half; zero-init so modality tagging starts inert.
        self.modality_embed = nn.Embedding(2, d_model)
        nn.init.zeros_(self.modality_embed.weight)

        self.latent_queries = nn.Parameter(torch.randn(int(num_latents), d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.pool = nn.TransformerDecoder(layer, num_layers=num_layers)

    def forward(self, obs_latent: torch.Tensor, future_latent: torch.Tensor) -> torch.Tensor:
        """obs_latent [B,C,1,H,W] (clean o_t), future_latent [B,C,F,H,W] (z0_hat) -> [B,M,D]."""
        if obs_latent.ndim != 5 or future_latent.ndim != 5:
            raise ValueError(
                f"latents must be 5D [B,C,T,H,W], got {tuple(obs_latent.shape)} and {tuple(future_latent.shape)}"
            )
        if future_latent.shape[2] < 1:
            raise ValueError("`future_latent` must contain at least one latent frame.")
        x = torch.cat([obs_latent, future_latent], dim=2)
        batch_size, channels, num_frames, height, width = x.shape
        if width % 2 != 0:
            raise ValueError(f"dual-stream latent width must be even (RGB|PM halves), got {width}")

        tokens = x.permute(0, 2, 3, 4, 1).reshape(batch_size, num_frames * height * width, channels)
        tokens = self.in_proj(self.in_norm(tokens))

        device = tokens.device
        frame_idx = torch.arange(num_frames, device=device).clamp(max=self.max_latent_frames - 1)
        frame_idx = frame_idx.repeat_interleave(height * width)
        modality_idx = (torch.arange(width, device=device) >= (width // 2)).long()
        modality_idx = modality_idx.repeat(height).repeat(num_frames)
        spatial_pe = _spatial_sincos_2d(self.d_model, height, width, device, tokens.dtype)
        spatial_pe = spatial_pe.repeat(num_frames, 1)

        tokens = tokens + self.frame_embed(frame_idx) + self.modality_embed(modality_idx) + spatial_pe

        queries = self.latent_queries.to(tokens.dtype).unsqueeze(0).expand(batch_size, -1, -1)
        return self.pool(tgt=queries, memory=tokens)


class ActionFrom4DHead(nn.Module):
    """Flow-matching velocity head conditioned on predicted clean 4D latents.

    forward(noisy_action, timestep, obs_latent, future_latent, context, context_mask)
    -> predicted action velocity [B, Ha, action_dim], same target space as the
    main action expert (target = noise - action under WanContinuousFlowMatchScheduler).
    """

    def __init__(
        self,
        action_dim: int = 7,
        latent_dim: int = 48,
        d_model: int = 1024,
        num_heads: int = 16,
        num_decoder_layers: int = 4,
        num_context_layers: int = 2,
        num_latents: int = 128,
        freq_dim: int = 256,
        text_dim: int = 4096,
        max_action_horizon: int = 64,
        max_latent_frames: int = 32,
    ):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.d_model = int(d_model)
        self.max_action_horizon = int(max_action_horizon)

        self.context_encoder = Pred4DContextEncoder(
            latent_dim=latent_dim,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_context_layers,
            num_latents=num_latents,
            max_latent_frames=max_latent_frames,
        )
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d_model))

        self.action_embed = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.t_proj = nn.Sequential(
            nn.Linear(self.freq_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_decoder_layers)

        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, action_dim)
        # Zero-init output: initial prediction (and thus initial gradient into the
        # video branch through z0_hat) is exactly zero -> built-in warmup.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
        obs_latent: torch.Tensor,
        future_latent: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noisy_action.ndim != 3:
            raise ValueError(f"`noisy_action` must be 3D [B, Ha, a_dim], got {tuple(noisy_action.shape)}")
        batch_size, action_horizon, _ = noisy_action.shape
        if action_horizon > self.max_action_horizon:
            raise ValueError(
                f"action horizon {action_horizon} exceeds max_action_horizon={self.max_action_horizon}"
            )

        mem_4d = self.context_encoder(obs_latent, future_latent)
        mem_text = self.text_proj(context)
        memory = torch.cat([mem_4d, mem_text], dim=1)
        memory_key_padding_mask = None
        if context_mask is not None:
            pad_4d = torch.zeros(
                (batch_size, mem_4d.shape[1]), dtype=torch.bool, device=memory.device
            )
            # nn.TransformerDecoder semantics: True = ignore; context_mask: True = valid.
            memory_key_padding_mask = torch.cat([pad_4d, ~context_mask.bool()], dim=1)

        queries = self.action_embed(noisy_action)
        horizon_pe = sinusoidal_embedding_1d(
            self.d_model, torch.arange(action_horizon, device=queries.device, dtype=torch.float32)
        ).to(queries.dtype)
        queries = queries + horizon_pe.unsqueeze(0)

        t_emb = sinusoidal_embedding_1d(self.freq_dim, timestep.to(torch.float32)).to(queries.dtype)
        queries = queries + self.t_proj(t_emb).unsqueeze(1)

        hidden = self.decoder(
            tgt=queries, memory=memory, memory_key_padding_mask=memory_key_padding_mask
        )
        return self.out_proj(self.out_norm(hidden))
