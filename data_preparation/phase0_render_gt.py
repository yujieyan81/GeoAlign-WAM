"""phase0_libero: replay LIBERO demos -> per-camera RGB + GT-depth isotropic pointmap
+ action(raw) + proprio(8), FULL episode, frame-aligned. GeoAlignWAM 4D Step 1 (Route B).

Usage: phase0_libero.py <WORKER> <NWORK> <HDF5> <OUT_DIR>
Env:   PM_NORM_MODE=perframe_iso|global_iso (default perframe_iso)
       PM_KEEP_RAW_NPY    keep raw per-cam pointmap npy (DEFAULT ON; set 0 to disable; Step C reads it for exact geometry)
       PM_VERIFY_ALIGN=1   demo0/frame0: print render-vs-stored RGB diff (finding #1)

Notes:
- env built from bddl (TASK_MAPPING) + set_state per frame; NO stale model_xml (avoids gen-machine asset paths).
- bddl resolved from HDF5 filename + suite dir (env_args bddl name is stale).
- geometry uses the validated phase0_human convention (flipud rgb+depth); RGB therefore = flipud(stored). Step2 matches GeoAlignWAM flip on both rgb+pm together.
- isotropic: ONE center[t]/scale over BOTH cameras (shared) -> consistent base-frame geometry. NEAREST resize for pm, INTER_AREA for rgb.
- NO 5fps subsample / NO window cut / NO phase2 precompute (GeoAlignWAM windows + VAE-encodes on the fly).
"""
import os, json, sys, glob, shutil
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, h5py, imageio.v3 as iio, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))  # self-contained: common/pointmap_geom
import pointmap_geom as geom
import libero.libero.utils.utils as libero_utils
from libero.libero.envs import TASK_MAPPING
from libero.libero import get_libero_path
from robosuite.utils import camera_utils as cu

WORKER = int(sys.argv[1]); NWORK = int(sys.argv[2]); HDF5 = sys.argv[3]; OUT = sys.argv[4]
os.makedirs(OUT, exist_ok=True)
CAMS = ["agentview", "robot0_eye_in_hand"]   # physical cameras enabled in env (orbit reuses agentview)
CAM_TAG = {"agentview": "agentview", "robot0_eye_in_hand": "eye_in_hand"}
# --- multi-view orbit panels (X+eih). PM_ORBIT_YAWS unset => single-view 2cam (byte-identical). ---
# e.g. PM_ORBIT_YAWS="-60,-30,0,30,60" -> 5 orbited agentviews + 1 eih (panel tags av_y0..av_y4, eye_in_hand).
PM_ORBIT_YAWS = os.environ.get("PM_ORBIT_YAWS", "")
PM_ORBIT_PITCH = float(os.environ.get("PM_ORBIT_PITCH", "0"))
# --- topdown 3-stripe mode (PM_TOPDOWN_PITCH set => agentview + eih + single top-down). ---
# Panels carry a per-panel pitch now: (tag, cam, yaw, pitch). The top-down GT panel renders the real
# agentview camera orbited to yaw=0/pitch=PM_TOPDOWN_PITCH; its frame-0 is replaced by phase1's holey
# reprojection. The agentview panel uses explicit yaw=0/pitch=0 (RESTORES pristine pose each frame,
# undoing the previous frame's top-down rotation).
PM_TOPDOWN_PITCH = os.environ.get("PM_TOPDOWN_PITCH", "")
# --- birdview topdown 3-stripe mode (PM_TOPDOWN_VIEW=birdview): agentview + eih + overhead birdview. ---
# The topdown GT panel (cam=="birdview", handled specially in the render loop) renders the fixed overhead
# birdview camera cropped to the table (geom.render_birdview_topdown). Its frame-0 is replaced in phase1
# by the holey reprojection of the agentview-visible cloud onto the SAME birdview crop.
PM_TOPDOWN_VIEW = os.environ.get("PM_TOPDOWN_VIEW", "")
if PM_TOPDOWN_VIEW == "birdview":
    PANELS = [("agentview", "agentview", 0.0, 0.0),
              ("eye_in_hand", "robot0_eye_in_hand", None, None),
              ("topdown", "birdview", None, None)]
    CAMS = ["agentview", "robot0_eye_in_hand", "birdview"]   # enable birdview render in env
elif PM_TOPDOWN_PITCH != "":
    _tp = float(PM_TOPDOWN_PITCH)
    PANELS = [("agentview", "agentview", 0.0, 0.0),
              ("eye_in_hand", "robot0_eye_in_hand", None, None),
              ("topdown", "agentview", 0.0, _tp)]
elif PM_ORBIT_YAWS:
    _oy = [float(y) for y in PM_ORBIT_YAWS.split(",")]
    PANELS = [(f"av_y{k}", "agentview", y, PM_ORBIT_PITCH) for k, y in enumerate(_oy)] + [("eye_in_hand", "robot0_eye_in_hand", None, None)]
else:
    PANELS = [("agentview", "agentview", None, None), ("eye_in_hand", "robot0_eye_in_hand", None, None)]
PANEL_TAGS = [p[0] for p in PANELS]          # ordering = grid row order (each panel = one [RGB|PM] stripe)
NAT = 256; OUTH, OUTW = 224, 224
DEPTH_LO, DEPTH_HI = 0.02, 5.0
PM_DIST_CAP = float(os.environ.get("PM_DIST_CAP", "2.0"))   # base-frame dist cap (m): drop far bg (wall) so min/max scale not inflated by ~0.3% outliers; 0=disable
PM_FLOOR_CROP = os.environ.get("PM_FLOOR_CROP", "1") == "1"          # drop points below table top (floor) before center/scale -> objects fill the range
PM_Z_FLOOR_MARGIN = float(os.environ.get("PM_Z_FLOOR_MARGIN", "0.05"))  # keep table surface: crop Z_base < z_table - margin
BASE_BODY = "robot0_base"
FPS = 20
PM_MODE = os.environ.get("PM_NORM_MODE", "perframe_iso")
PM_WS_CENTER = os.environ.get("PM_WS_CENTER", "")   # workspace mode: fixed center "x,y,z" base frame (constant all frames/cams)
PM_WS_SCALE = os.environ.get("PM_WS_SCALE", "")     # workspace mode: fixed isotropic scale (scalar)
KEEP_NPY = os.environ.get("PM_KEEP_RAW_NPY", "1") == "1"
VERIFY = os.environ.get("PM_VERIFY_ALIGN") == "1"
NOOP_MODE = os.environ.get("PM_NOOP_MODE", "trim")   # trim=C4b(default, video-friendly), full=C4c, none=C4a (ablation)
NUM_FRAMES = 33                                       # GeoAlignWAM obs/video window; MIN_FRAMES must >= this AND cover action horizon (num_frames-1). Resync if obs_size/stride/suite change.
MIN_FRAMES = int(os.environ.get("PM_MIN_FRAMES", str(NUM_FRAMES)))

f = h5py.File(HDF5, "r"); d = f["data"]
ea = json.loads(d.attrs["env_args"]); problem_name = ea["problem_name"]; ek = dict(ea["env_kwargs"])
suite = os.path.basename(os.path.dirname(HDF5))
task = os.path.basename(HDF5).replace("_demo.hdf5", "")
local_bddl = os.path.join(get_libero_path("bddl_files"), suite, task + ".bddl")
assert os.path.exists(local_bddl), f"bddl missing: {local_bddl}"
ek["bddl_file_name"] = local_bddl
libero_utils.update_env_kwargs(ek, camera_depths=True, camera_names=CAMS,
                               camera_heights=NAT, camera_widths=NAT,
                               has_offscreen_renderer=True, has_renderer=False, use_camera_obs=True)
INSTR = json.loads(d.attrs["problem_info"]).get("language_instruction", task)

env = TASK_MAPPING[problem_name](**ek)
env.reset()

demos = sorted([k for k in d if k.startswith("demo_")], key=lambda k: int(k.split("_")[1]))
mine = [x for i, x in enumerate(demos) if i % NWORK == WORKER]
_cap = int(os.environ.get("MAX_DEMOS", "0"))
if _cap > 0:
    mine = mine[:_cap]


def Tbw():
    return geom.Tbw(env, BASE_BODY)


def render_cam(c):
    return geom.render_cam(env, c, NAT, OUTH, OUTW, DEPTH_LO, DEPTH_HI, BASE_BODY)


def atomic_mp4(path, frames_u8, lossless=False):
    tmp = path.replace(".mp4", ".tmp.mp4")
    if lossless:  # pointmap: libx264rgb + rgb24 -> byte-exact RGB round-trip (yuv444p had ~2 u8 RGB<->YUV matrix rounding)
        import imageio.v2 as _v2
        _v2.mimwrite(tmp, frames_u8, fps=FPS, codec="libx264rgb", pixelformat="rgb24", output_params=["-crf", "0"], macro_block_size=1)
    else:
        iio.imwrite(tmp, frames_u8, fps=FPS)
    if (not os.path.exists(tmp)) or os.path.getsize(tmp) == 0:
        raise RuntimeError(f"mp4 write failed {path}")
    os.replace(tmp, path)


def is_noop(action, prev_action=None, threshold=1e-4):
    # openvla regenerate_libero_dataset.py: eef-delta near-zero AND gripper unchanged vs prev KEPT action
    if prev_action is None:
        return np.linalg.norm(action[:-1]) < threshold
    return np.linalg.norm(action[:-1]) < threshold and action[-1] == prev_action[-1]


def noop_keep_indices(actions, mode="trim"):
    if mode == "none":                                   # C4a: no filter
        return np.arange(len(actions))
    keep, prev = [], None                                # openvla full filter; prev = last KEPT action
    for i, a in enumerate(actions):
        if is_noop(a, prev):
            continue
        keep.append(i); prev = a
    keep = np.array(keep, dtype=int)
    if mode == "full":                                   # C4c: drop every no-op (incl middle) -> ablation only (breaks video dynamics)
        return keep
    if mode == "trim":                                   # C4b(default): keep contiguous [first..last non-noop], strip only head/tail idle
        return np.arange(keep[0], keep[-1] + 1) if len(keep) else keep
    raise ValueError(f"bad PM_NOOP_MODE={mode}")


# table-top height in robot-base frame (sim ground-truth via env.workspace_offset; robust to per-scene table height)
Z_TABLE_BASE = geom.z_table_base(env, BASE_BODY, PM_FLOOR_CROP)   # None if floor arena / unavailable / disabled
print(f"[floor] z_table_base={Z_TABLE_BASE} margin={PM_Z_FLOOR_MARGIN}", flush=True)

nw = 0
for ddemo in mine:
    g = d[ddemo]; states = g["states"][()]; T = len(states)
    actions = g["actions"][()].astype(np.float32)            # (T,7) raw, gripper {-1,1}
    proprio = np.concatenate([g["obs/ee_states"][()], g["obs/gripper_states"][()]], -1).astype(np.float32)  # (T,8)
    keep = noop_keep_indices(actions, NOOP_MODE)                      # C0: openvla no_noops on RAW actions BEFORE normalization
    if len(keep) == 0:
        print(f"[SKIP] {ddemo} reason=all_noop", flush=True); continue
    states = states[keep]; actions = actions[keep]; proprio = proprio[keep]; T = len(keep)
    if T < MIN_FRAMES:                                                # too short for GeoAlignWAM obs window -> skip + log
        print(f"[SKIP] {ddemo} reason=too_short_{T}<{MIN_FRAMES}", flush=True); continue
    rgb_cam = {tag: [] for tag in PANEL_TAGS}; pm_cam = {tag: [] for tag in PANEL_TAGS}
    for t in range(T):
        env.sim.set_state_from_flattened(states[t]); env.sim.forward()
        for tag, cam, yaw, pitch in PANELS:
            if cam == "birdview":          # overhead birdview cropped to table (shared geom; == eval/phase1)
                rgb_r, pm_r = geom.render_birdview_topdown(env, OUTH, OUTW, BASE_BODY)
            else:
                if yaw is not None:
                    geom._apply_cam_angle(env, cam, yaw=yaw, pitch=pitch)  # orbit/tilt agentview (no-op for eih)
                rgb_r, pm_r = render_cam(cam)
            rgb_cam[tag].append(rgb_r); pm_cam[tag].append(pm_r)
    rgb_cam = {tag: np.stack(rgb_cam[tag]) for tag in PANEL_TAGS}            # (T,224,224,3) u8
    pm_cam = {tag: np.stack(pm_cam[tag]).astype(np.float32) for tag in PANEL_TAGS}  # (T,224,224,3) +NaN
    if PM_DIST_CAP > 0:  # drop far bg (wall) before center/scale: avoids min/max bbox inflation by outliers
        for tag in PANEL_TAGS:
            geom.apply_dist_cap(pm_cam[tag], PM_DIST_CAP)
    floor_crop_ratio = None; floor_n_cropped = None; floor_n_valid = None
    if Z_TABLE_BASE is not None:  # drop floor/below-table (sim table height) so scale fits the workspace, not the floor
        _ncrop = 0; _nvalid = 0
        for tag in PANEL_TAGS:
            _nc, _nv = geom.apply_floor_crop(pm_cam[tag], Z_TABLE_BASE, PM_Z_FLOOR_MARGIN)
            _ncrop += _nc; _nvalid += _nv
        floor_n_cropped = _ncrop; floor_n_valid = _nvalid
        floor_crop_ratio = _ncrop / max(_nvalid, 1)
    valid_ratio_by_camera = {}                                              # #3b: per-panel per-frame valid-ratio stats (post-crop)
    for tag in PANEL_TAGS:
        _vr = np.isfinite(pm_cam[tag]).all(-1).reshape(T, -1).mean(axis=1)  # (T,) per-frame valid fraction
        valid_ratio_by_camera[tag] = dict(min=float(_vr.min()), p01=float(np.percentile(_vr, 1)), mean=float(_vr.mean()))
        if float(np.percentile(_vr, 1)) < 0.05:
            print(f"[warn] {ddemo} {tag} low valid p01={np.percentile(_vr,1):.3f}", flush=True)

    if VERIFY and "agentview" in rgb_cam:   # single-view only; multi-view orbits don't match stored agentview_rgb
        rr = cv2.resize(rgb_cam["agentview"][0], (128, 128))
        st = g["obs/agentview_rgb"][int(keep[0])]
        dno = np.abs(rr.astype(int) - st.astype(int)).mean()
        dfl = np.abs(rr.astype(int) - np.flipud(st).astype(int)).mean()
        print(f"[ALIGN] {ddemo} f0 agentview meanabsdiff no-flip={dno:.2f} stored-flip={dfl:.2f} (min=aligned)", flush=True)

    # joint isotropic over ALL panels (shared center[t]/scale)
    allpm = np.concatenate([pm_cam[tag].reshape(T, -1, 3) for tag in PANEL_TAGS], axis=1)  # (T, P*N, 3)
    if not np.isfinite(allpm).all(-1).any(axis=1).all():
        print(f"[SKIP] {ddemo} reason=all_nan_frame", flush=True); continue
    if PM_MODE == "perframe_iso":
        mn = np.nanmin(allpm, axis=1, keepdims=True); mx = np.nanmax(allpm, axis=1, keepdims=True)   # (T,1,3)
        center = ((mn + mx) / 2.0).reshape(T, 1, 1, 3)
        center_store = center.reshape(T, 3).tolist()
        scale = float(((mx - mn) / 2.0).max())
    elif PM_MODE == "global_iso":
        mn = np.nanmin(allpm, axis=(0, 1), keepdims=True); mx = np.nanmax(allpm, axis=(0, 1), keepdims=True)
        center = ((mn + mx) / 2.0).reshape(1, 1, 1, 3)
        center_store = center.reshape(3).tolist()
        scale = float(((mx - mn) / 2.0).max())
    elif PM_MODE == "workspace":   # fixed physical workspace bound (constant all frames+cameras); view/time-invariant
        if not PM_WS_CENTER or not PM_WS_SCALE:
            raise ValueError("PM_NORM_MODE=workspace requires PM_WS_CENTER='x,y,z' and PM_WS_SCALE=scalar")
        _wc = np.array([float(v) for v in PM_WS_CENTER.split(",")], dtype=np.float64)
        center = _wc.reshape(1, 1, 1, 3)
        center_store = _wc.tolist()
        scale = float(PM_WS_SCALE)
    else:
        raise ValueError(f"bad PM_NORM_MODE={PM_MODE}")
    if (not np.isfinite(scale)) or scale <= 1e-6:
        print(f"[SKIP] {ddemo} reason=bad_scale_{scale}", flush=True); continue

    sid = f"{suite}_{task}_{ddemo.replace('demo_', '')}"
    od = f"{OUT}/{sid}"
    for _stale in glob.glob(od + ".tmp.*"):                # this sid's stale tmp (each sid = one worker) -> clean
        shutil.rmtree(_stale, ignore_errors=True)
    od_tmp = f"{od}.tmp.w{WORKER}.pid{os.getpid()}"
    os.makedirs(od_tmp, exist_ok=True)
    for tag in PANEL_TAGS:
        atomic_mp4(f"{od_tmp}/rgb_{tag}.mp4", rgb_cam[tag])
        u8 = geom.iso_u8(pm_cam[tag], center, scale)
        atomic_mp4(f"{od_tmp}/pointmap_{tag}.mp4", u8, lossless=True)
        if KEEP_NPY:
            np.save(f"{od_tmp}/pointmap_{tag}.npy", pm_cam[tag])
    np.save(f"{od_tmp}/actions.npy", actions)
    np.save(f"{od_tmp}/proprio.npy", proprio)
    open(f"{od_tmp}/instruction.txt", "w").write(INSTR)
    meta = dict(source="libero_replay", suite=suite, task=task, source_demo=ddemo,
                instruction=INSTR, fps=FPS, n_frames=int(T), cameras=CAMS,
                camera_file_tags=PANEL_TAGS,
                multiview_orbit_yaws=([p[2] for p in PANELS if p[2] is not None] or None),
                multiview_orbit_pitch=(PM_ORBIT_PITCH if PM_ORBIT_YAWS else None),
                topdown_pitch=(float(PM_TOPDOWN_PITCH) if PM_TOPDOWN_PITCH != "" else None),
                topdown_view=(PM_TOPDOWN_VIEW or None),
                topdown_birdview_bbox=(list(geom.BIRDVIEW_TABLE_BBOX) if PM_TOPDOWN_VIEW == "birdview" else None),
                per_camera_res=[OUTH, OUTW], render_nat=NAT, base_frame=BASE_BODY,
                pointmap_depth_mask=[DEPTH_LO, DEPTH_HI], pm_dist_cap=PM_DIST_CAP,
                pm_floor_crop_enabled=bool(Z_TABLE_BASE is not None),
                pm_z_table_base=(float(Z_TABLE_BASE) if Z_TABLE_BASE is not None else None), pm_z_floor_margin=PM_Z_FLOOR_MARGIN,
                pm_z_floor_threshold=(float(Z_TABLE_BASE - PM_Z_FLOOR_MARGIN) if Z_TABLE_BASE is not None else None),
                pm_floor_crop_ratio=(float(floor_crop_ratio) if floor_crop_ratio is not None else None),
                pm_floor_crop_n_cropped=floor_n_cropped, pm_floor_crop_n_valid_before=floor_n_valid,
                valid_ratio_by_camera=valid_ratio_by_camera, pm_raw_npy_saved=bool(KEEP_NPY),
                action_dim=7, action_note="raw LIBERO OSC delta6+gripper{-1,1}; gripper->[0,1] deferred to Step2; openvla no_noops (eef-delta-norm<1e-4 & gripper-unchanged); actual mode in noop_filter_mode",
                proprio_dim=8, proprio_note="ee_states(6)+gripper_states(2)",
                pm_norm_scheme={"perframe_iso": "isotropic_perframe_sharedscale", "global_iso": "isotropic_global_sharedscale", "workspace": "workspace_fixed_iso"}.get(PM_MODE, PM_MODE),
                pm_center=center_store, pm_scale=scale, pm_invalid_fill="normalized_zero",
                pm_pipeline="phase0_libero", rgb_convention="flipud(stored_agentview_rgb)",
                noop_filter_mode=NOOP_MODE, n_frames_original=int(len(g["states"])), n_frames_kept=int(T),
                keep_indices=[int(x) for x in keep], trim_start=int(keep[0]), trim_end=int(keep[-1]))
    json.dump(meta, open(f"{od_tmp}/meta.json", "w"), indent=1)
    if os.path.exists(od):                                 # atomic swap (rerun-safe; od within OUT)
        shutil.rmtree(od)
    os.rename(od_tmp, od)
    nw += 1
    print(f"[w{WORKER}] {sid} done ({nw}) T={T} pm_nan%={np.isnan(allpm).mean()*100:.1f} scale={scale:.3f}", flush=True)
print(f"[w{WORKER}] DONE total={nw}")
