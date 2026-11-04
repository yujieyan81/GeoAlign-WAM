"""phase2: phase0 multi-view GT -> GeoAlignWAM-vendored LeRobot v2.1 (GeoAlignWAM-native).
Single-view: 4 keys. Multi-view (X+eih): 12 GT keys (rgb/pm x6, grid order). GT-PM re-iso'd from raw npy.
GeoAlignWAM-native first-frame condition: frame 0 of the ORBIT views (all but av_y2/eih) is baked HOLEY
(phase1 ff_rgb/ff_pm reproject); av_y2/eih frame 0 + all frames 1+ stay GT. Model reads frame 0 as the
first-frame condition (Wan VAE first latent = frame 0 only -> orbit GT in frames 1+ doesn't leak). No cond/mask.
Opt-2: use vendored LeRobotDataset.create/add_frame/save_episode (== GeoAlignWAM reader, max compat),
manually PIL-write each frame image to _get_image_file_path (restore the commented _save_image);
save_episode's encode_episode_videos then encodes mp4. PM written from RAW npy re-applying iso
(center/scale from meta) -> uint8 (no double H264). gripper raw -1=open,+1=close -> RLDS 1=open,0=close. center/scale -> extras sidecar.
Usage: convert_libero_4d_lerobot.py <PHASE0_DIR> <OUT_LEROBOT_DIR> [--limit N]
"""
import os, sys, json, argparse
import numpy as np
from pathlib import Path
from PIL import Image
import imageio.v3 as iio

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
from geoalign_wam.datasets.lerobot.lerobot.lerobot_dataset import LeRobotDataset

ap = argparse.ArgumentParser()
ap.add_argument("phase0"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--fps", type=int, default=20)
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--nwork", type=int, default=1)
args = ap.parse_args()

H = W = 224
# discover episodes first: need one meta to detect single-view vs multi-view panel layout.
samples = sorted([d for d in Path(args.phase0).iterdir() if d.is_dir() and (d / "meta.json").exists()])
samples = samples[args.worker::args.nwork]   # shard for parallel conversion (each worker -> own lerobot dir)
if args.limit > 0:
    samples = samples[: args.limit]
if not samples:
    print("[convert] no episodes; nothing to do"); sys.exit(0)

# panel layout from first episode's meta. single-view => legacy 4 keys (byte-identical);
# multi-view (X+eih) => per-panel rgb_<tag>/pm_<tag> keys in GRID order (each panel = adjacent [rgb, pm]).
_tags = json.load(open(samples[0] / "meta.json")).get("camera_file_tags", ["agentview", "eye_in_hand"])
MULTIVIEW = (_tags != ["agentview", "eye_in_hand"])
if MULTIVIEW:
    PANEL_TAGS = list(_tags)
    IMG_KEYS = [k for t in PANEL_TAGS for k in (f"rgb_{t}", f"pm_{t}")]   # grid order: panel = [rgb, pm] adjacent
    KEY_SRC = {**{f"rgb_{t}": ("rgb", t) for t in PANEL_TAGS}, **{f"pm_{t}": ("pm", t) for t in PANEL_TAGS}}
    # GeoAlignWAM-native: holey views get a HOLEY frame-0 condition (no-leakage); REAL observed views keep GT frame-0.
    # Observed real panels: 5view -> {av_y2, eye_in_hand}; topdown -> {agentview, eye_in_hand}. Anything else is holey.
    _OBSERVED = {"av_y2", "agentview", "eye_in_hand"}
    ORBIT_SET = set(t for t in PANEL_TAGS if t not in _OBSERVED)
else:
    IMG_KEYS = ["image", "wrist_image", "image_pointmap", "wrist_image_pointmap"]
    KEY_SRC = {"image": ("rgb", "agentview"), "wrist_image": ("rgb", "eye_in_hand"),
               "image_pointmap": ("pm", "agentview"), "wrist_image_pointmap": ("pm", "eye_in_hand")}
    ORBIT_SET = set()
RGB_KEYS = [k for k in IMG_KEYS if KEY_SRC[k][0] == "rgb"]
PM_KEYS = [k for k in IMG_KEYS if KEY_SRC[k][0] == "pm"]

# HOLEY_STREAMS=1 (mismatch fix): GT streams stay ALL-real (no frame-0 bake); the per-frame holey
# conditioning lives in two PARALLEL streams written from phase1b holey_topdown_allframes.npz.
# The training dataset swaps the window conditioning frame topdown stripe from these streams.
HOLEY_MODE = os.environ.get("HOLEY_STREAMS", "0") == "1"
if HOLEY_MODE:
    if not (MULTIVIEW and "topdown" in PANEL_TAGS):
        raise ValueError("HOLEY_STREAMS=1 requires the topdown multiview layout")
    ORBIT_SET = set()   # GT streams stay ALL-real; holey conditioning goes to extras/holey_topdown sidecars

features = {f"observation.images.{k}": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channel"]} for k in IMG_KEYS}
features["observation.state"] = {"dtype": "float32", "shape": (8,), "names": ["state"]}
features["action"] = {"dtype": "float32", "shape": (7,), "names": ["action"]}

out = Path(args.out)
if out.exists():
    import shutil; shutil.rmtree(out)
ds = LeRobotDataset.create(repo_id=str(out), fps=args.fps, features=features,
                           robot_type="Panda", use_videos=True, video_codec="h264")
extras = out / "extras" / "pm_center_scale"; extras.mkdir(parents=True, exist_ok=True)
holey_dir = out / "extras" / "holey_topdown"
if HOLEY_MODE:
    holey_dir.mkdir(parents=True, exist_ok=True)
print(f"[convert] {len(samples)} episodes -> {out} | {('MULTIVIEW %dpanel' % len(PANEL_TAGS)) if MULTIVIEW else 'single-view'} ({len(IMG_KEYS)} img keys)")

for ep_idx, sd in enumerate(samples):
    m = json.load(open(sd / "meta.json"))
    # guard: pm scheme (raise, NOT assert -> survives python -O) (codex #5)
    if not str(m.get("pm_norm_scheme", "")).startswith(("isotropic", "workspace")):
        raise ValueError(f"{sd.name}: pm_norm_scheme={m.get('pm_norm_scheme')} not isotropic_*")
    lang = m.get("instruction", m.get("task", "do the task"))
    center = np.array(m["pm_center"], np.float32)   # [F,3] (perframe) or [3] (global)
    scale = float(m["pm_scale"])
    actions = np.load(sd / "actions.npy").astype(np.float32)        # (T,7)
    proprio = np.load(sd / "proprio.npy").astype(np.float32)        # (T,8)
    T = actions.shape[0]
    rgb = {k: iio.imread(str(sd / f"rgb_{KEY_SRC[k][1]}.mp4"), plugin="FFMPEG") for k in RGB_KEYS}
    pmraw = {k: np.load(sd / f"pointmap_{KEY_SRC[k][1]}.npy").astype(np.float32) for k in PM_KEYS}

    hol_rgb_s = hol_pm_s = None
    if HOLEY_MODE:
        hp = sd / "holey_topdown_allframes.npz"
        if not hp.exists():
            raise ValueError(f"{sd.name}: missing holey_topdown_allframes.npz (run phase1b first)")
        with np.load(hp) as _z:
            hol_rgb_s = np.array(_z["rgb"]); hol_pm_s = np.array(_z["pm_u8"])
        if (hol_rgb_s.shape != (T, H, W, 3) or hol_pm_s.shape != (T, H, W, 3)
                or hol_rgb_s.dtype != np.uint8 or hol_pm_s.dtype != np.uint8):
            raise ValueError(f"{sd.name}: holey streams bad shape/dtype rgb={hol_rgb_s.shape}/{hol_rgb_s.dtype} pm={hol_pm_s.shape}/{hol_pm_s.dtype} T={T}")

    # GeoAlignWAM-native: bake HOLEY first frame into frame 0 of orbit views (av_y2/eih stay GT; frames 1+ all GT).
    # ff_rgb/ff_pm from phase1 (holey reproject of av_y2 frame-0 cloud); holey iso-PM already uint8 [0,255].
    ff_rgb = ff_pm = None
    if ORBIT_SET and (sd / f"ff_rgb_{next(iter(ORBIT_SET))}.png").exists():
        ff_rgb = {t: np.asarray(iio.imread(sd / f"ff_rgb_{t}.png"))[..., :3].astype(np.uint8) for t in ORBIT_SET}
        ff_pm = {t: np.load(sd / f"ff_pm_{t}.npy").astype(np.uint8) for t in ORBIT_SET}
        for t in ORBIT_SET:
            for nm, arr in (("ff_rgb", ff_rgb[t]), ("ff_pm", ff_pm[t])):
                if tuple(arr.shape) != (H, W, 3):
                    raise ValueError(f"{sd.name}: {nm}[{t}] {arr.shape} vs ({H},{W},3)")

    # ---- guards (codex review) ----
    if T == 0:
        print(f"[skip] {sd.name}: empty episode"); continue                       # #8
    if not (np.isfinite(scale) and scale > 1e-6):
        raise ValueError(f"{sd.name}: bad pm_scale={scale}")                      # #4
    if proprio.shape != (T, 8) or actions.shape != (T, 7):                        # #1
        raise ValueError(f"{sd.name}: action{actions.shape}/proprio{proprio.shape} vs T={T}")
    if center.ndim == 2 and center.shape != (T, 3):                               # #1/#2
        raise ValueError(f"{sd.name}: pm_center{center.shape} vs (T={T},3)")
    for _c in rgb:
        if rgb[_c].shape[0] != T or tuple(rgb[_c].shape[1:]) != (H, W, 3):        # #1/#3
            raise ValueError(f"{sd.name}: rgb[{_c}] {rgb[_c].shape} vs (T={T},{H},{W},3)")
    for _c in pmraw:
        if pmraw[_c].shape[0] != T or tuple(pmraw[_c].shape[1:]) != (H, W, 3):    # #1/#3
            raise ValueError(f"{sd.name}: pmraw[{_c}] {pmraw[_c].shape} vs (T={T},{H},{W},3)")
    _g = actions[:, 6]                                                            # #6
    if not np.all(np.isin(np.round(_g, 3), [-1.0, 1.0])):
        raise ValueError(f"{sd.name}: gripper not in {{-1,1}}: uniq={np.unique(np.round(_g,3))[:6]}")
    # LIBERO raw uses physical gripper {-1=open,+1=close}; GeoAlignWAM/RLDS expects {1=open,0=close}.
    actions[:, 6] = (1.0 - _g) / 2.0

    def pm_u8(raw, t):  # raw[t] (H,W,3) base XYZ -> iso uint8
        c = center[t] if center.ndim == 2 else center
        iso = (raw[t] - c) / scale
        iso = np.where(np.isfinite(iso), iso, 0.0)
        return ((np.clip(iso, -1, 1) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    ep_buf_idx = ds.episode_buffer["episode_index"]
    for fi in range(T):
        imgs = {}
        for k in IMG_KEYS:   # grid order: each panel's [rgb, pm]
            kind, tag = KEY_SRC[k]
            if fi == 0 and ff_rgb is not None and tag in ORBIT_SET:
                imgs[f"observation.images.{k}"] = ff_rgb[tag] if kind == "rgb" else ff_pm[tag]  # holey frame-0 condition
            elif kind == "rgb":
                imgs[f"observation.images.{k}"] = rgb[k][fi].astype(np.uint8)
            else:
                imgs[f"observation.images.{k}"] = pm_u8(pmraw[k], fi)
        frame = dict(imgs)
        frame["observation.state"] = proprio[fi]
        frame["action"] = actions[fi]
        # vendored add_frame hardcodes len(task)==4; `task` is per-frame metadata, NOT per-image-key.
        # Keep the original 4-element form (works single- & multi-view; only `imgs` scales to 12 keys).
        ds.add_frame(frame, task=[lang, lang, "good", "good"])
        # restore commented _save_image: PIL-write to the path add_frame recorded
        for k in imgs:
            p = Path(ds.episode_buffer[k][-1]); p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(imgs[k]).save(p)
    ds.save_episode()
    if HOLEY_MODE:
        import shutil as _sh
        _dst = holey_dir / f"episode_{ep_buf_idx:06d}.npz"
        _sh.copyfile(sd / "holey_topdown_allframes.npz", _dst)
        with np.load(_dst) as _chk:
            if (_chk["rgb"].shape != (T, H, W, 3) or _chk["pm_u8"].shape != (T, H, W, 3)
                    or _chk["rgb"].dtype != np.uint8 or _chk["pm_u8"].dtype != np.uint8
                    or _chk["hole_rate"].shape != (T,)):
                raise ValueError(f"{sd.name}: holey sidecar copy corrupt {_dst}")
    json.dump({"source_phase0_dir": str(sd), "trim_start": 0, "trim_end": 0,
               "center_shape": list(center.shape), "scale": scale, "scale_source": "pretrim",
               "pm_norm_scheme": m.get("pm_norm_scheme")}, open(extras / f"episode_{ep_buf_idx:06d}.json", "w"), indent=1)
    print(f"[convert] ep {ep_idx} ({sd.name}) T={T} done")
print("CONVERT_DONE")
