"""phase3 (GeoAlignWAM-native): VAE-encode for first-frame conditioning. in_dim=48, NO mask/cond channels.

Per episode produces:
  gt_latent          [48, T', 84, 28]  full GT canvas (all frames, 6 views)  -> the noised TARGET
  first_frame_latent [48, 1,  84, 28]  HOLEY first frame                      -> replaces noisy frame 0

Encode = dual-stream: split canvas width into RGB-half|PM-half, vae.encode each, cat on width (= GeoAlignWAM
_encode_video_latents / 4DNeX separate encode). Holey first frame: av_y2/eih frame0 from phase0 (FULL,
observed), orbit frame0 from phase1 (ff_*, HOLEY reproject -> no orbit GT -> no leakage). Also measures
PM-half latent mean/std (for geoalign_wam pm_latent_mean/std, currently null in geoalign_wam_4d.yaml).
Usage: phase3_vae_latent.py <PHASE0_DIR> <OUT_LATENT_DIR> [--limit N]
"""
import os, sys, glob, argparse
import numpy as np
import imageio.v3 as iio

TAGS = ["av_y0", "av_y1", "av_y2", "av_y3", "av_y4", "eye_in_hand"]
OBS = {"av_y2", "eye_in_hand"}     # observed -> full first frame (from phase0); others -> holey (phase1)
WS_CENTER = np.array([0.531, 0.063, 0.214], np.float32); WS_SCALE = 0.5793

# from geoalign_wam_4d.yaml video_dit_config (only needed to build the component loader; VAE is what we use)
VIDEO_DIT_CONFIG = dict(dual_stream=True, has_image_input=False, patch_size=[1, 2, 2], in_dim=48,
    hidden_dim=3072, ffn_dim=14336, freq_dim=256, text_dim=4096, out_dim=48, num_heads=24,
    attn_head_dim=128, num_layers=30, eps=1e-6, seperated_timestep=True, require_clip_embedding=False,
    require_vae_embedding=False, fuse_vae_embedding_in_latents=True, action_conditioned=False, action_dim=7)


def iso_u8(xyz):
    v = (xyz - WS_CENTER) / WS_SCALE
    v = np.where(np.isfinite(v), v, 0.0)
    return ((np.clip(v, -1, 1) + 1) * 127.5).clip(0, 255).astype(np.uint8)


def load_vae(device="cuda"):
    import torch
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
    from geoalign_wam.models.wan22.helpers.loader import load_wan22_ti2v_5b_components
    comp = load_wan22_ti2v_5b_components(
        device=device, torch_dtype=torch.bfloat16, model_id="Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id="Wan-AI/Wan2.1-T2V-1.3B", tokenizer_max_len=128, redirect_common_files=True,
        dit_config=VIDEO_DIT_CONFIG, skip_dit_load_from_pretrain=True, load_text_encoder=False)
    return comp.vae


def encode_dual(vae, canvas_u8, device):
    import torch
    x = torch.from_numpy(canvas_u8).float().div(127.5).sub(1.0).permute(3, 0, 1, 2)[None].to(device)  # [1,3,T,H,W]
    hw = x.shape[-1] // 2
    z_rgb = vae.encode(x[..., :hw].contiguous(), device=device)
    z_pm = vae.encode(x[..., hw:].contiguous(), device=device)
    return torch.cat([z_rgb, z_pm], dim=-1)  # [1,48,T',84,28]


def _rd(p): return iio.imread(p, plugin="FFMPEG")


def gt_canvas(ep):  # [T,1344,448,3]  all frames, 6 views, RGB(left)|PM(right); PM re-iso from raw npy
    rows = []
    for t in TAGS:
        rgb = _rd(f"{ep}/rgb_{t}.mp4")
        pm = np.stack([iso_u8(fr) for fr in np.load(f"{ep}/pointmap_{t}.npy")])
        rows.append(np.concatenate([rgb, pm], axis=2))     # [T,224,448,3]
    return np.concatenate(rows, axis=1)                    # [T,1344,448,3]


def holey_first_frame(ep):  # [1,1344,448,3]  frame0: av_y2/eih FULL, orbit HOLEY
    rows = []
    for t in TAGS:
        if t in OBS:
            rgb0 = _rd(f"{ep}/rgb_{t}.mp4")[0]
            pm0 = iso_u8(np.load(f"{ep}/pointmap_{t}.npy")[0])
        else:
            rgb0 = np.asarray(iio.imread(f"{ep}/ff_rgb_{t}.png"))[..., :3]
            pm0 = np.load(f"{ep}/ff_pm_{t}.npy")
        rows.append(np.concatenate([rgb0, pm0], axis=1))   # [224,448,3]
    return np.concatenate(rows, axis=0)[None]              # [1,1344,448,3]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("phase0"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    os.makedirs(a.out, exist_ok=True)
    vae = load_vae()
    eps = sorted(glob.glob(f"{a.phase0.rstrip('/')}/*/"))
    eps = [e for e in eps if os.path.exists(f"{e}/ff_rgb_av_y0.png")]   # has phase1 holey first frame
    if a.limit: eps = eps[: a.limit]
    pm_vals = []
    for ep in eps:
        sid = ep.rstrip("/").split("/")[-1]
        gt = encode_dual(vae, gt_canvas(ep), "cuda").float().cpu()         # [1,48,T',84,28]
        ff = encode_dual(vae, holey_first_frame(ep), "cuda").float().cpu()  # [1,48,1,84,28]
        torch.save({"gt_latent": gt[0], "first_frame_latent": ff[0]}, f"{a.out}/{sid}.pt")
        pm_vals.append(gt[0, :, :, :, gt.shape[-1] // 2:].flatten())        # PM-half latent for stats
        print("encoded", sid, "gt", tuple(gt[0].shape), "ff", tuple(ff[0].shape), flush=True)
    if pm_vals:
        allpm = torch.cat(pm_vals)
        print(f"=== PM-latent mean={allpm.mean():.4f} std={allpm.std():.4f} (-> geoalign_wam pm_latent_mean/std) ===")
    print("PHASE3_DONE")


if __name__ == "__main__":
    main()
