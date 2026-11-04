"""phase1 (GeoAlignWAM-native): render the HOLEY FIRST FRAME for first-frame conditioning.

Design (locked): in_dim=48, Wan2.2-native first-frame fusion, NO mask, NO cond channel.
The model's condition = the first frame REPLACED by the holey observation:
  av_y2 (center) + eih  -> FULL (real observation, taken from phase0)
  av_y0/y1/y3/y4 (orbit) -> HOLEY reproject from av_y2's frame-0 point cloud (no orbit GT -> no leakage)

So phase1 only needs FRAME 0, only the 4 ORBIT views, NO mask, NO all-frames -> tiny vs the old channel-concat.
For each episode (frame 0): render av_y2 -> point cloud -> reproject to orbit angles -> holey rgb + holey iso-pm.
Stored into the episode dir as ff_rgb_<tag>.png / ff_pm_<tag>.npy (orbit tags only). phase3 assembles the
full holey first-frame canvas (av_y2/eih frame0 from phase0 + these orbit frame0).
Reuses Uni3C point_rendering. Args: WORKER NWORK HDF5 OUTDIR [env MAX_DEMOS]
"""
import os, sys, json, glob
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, h5py, cv2, torch
from PIL import Image
import libero.libero.utils.utils as libero_utils
from libero.libero.envs import TASK_MAPPING
from libero.libero import get_libero_path
from robosuite.utils import camera_utils as cu
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common")); import pointmap_geom as geom
sys.path.insert(0, os.environ.get("UNI3C_DIR", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "third_party" / "Uni3C")))
from src.pointcloud import point_rendering
from pytorch3d.renderer import PointsRasterizationSettings

WORKER, NWORK, HDF5, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
NAT, OUTH, OUTW = 256, 224, 224
YAWS = [-60.0, -30.0, 0.0, 30.0, 60.0]
ORBIT = [0, 1, 3, 4]                       # av_y0,y1,y3,y4 (holey); idx2(yaw0)=av_y2=observed source
# WS box for holey-frame-0 iso. MUST match phase0 GT (PM_NORM_MODE=workspace PM_WS_CENTER/PM_WS_SCALE)
# AND eval (PM_CENTER_MODE=wsbound center + PM_INPUT_SCALE). Birdview overhead needs scale~0.70 (wider XY
# than agentview) to avoid clipping; env-driven so one place drives phase0/phase1/eval.
WS_CENTER = np.array([float(x) for x in os.environ.get("PM_WS_CENTER", "0.531,0.063,0.214").split(",")], np.float32)
WS_SCALE = float(os.environ.get("PM_WS_SCALE", "0.70"))
RS = PointsRasterizationSettings(image_size=(NAT, NAT), radius=0.008, points_per_pixel=8)

def iso_u8(xyz):
    v = (xyz - WS_CENTER) / WS_SCALE
    v = np.where(np.isfinite(v), v, 0.0)
    return ((np.clip(v, -1, 1) + 1) * 127.5).clip(0, 255).astype(np.uint8)

f = h5py.File(HDF5, "r"); d = f["data"]
ea = json.loads(d.attrs["env_args"]); ek = dict(ea["env_kwargs"])
suite = os.path.basename(os.path.dirname(HDF5)); task = os.path.basename(HDF5).replace("_demo.hdf5", "")
ek["bddl_file_name"] = os.path.join(get_libero_path("bddl_files"), suite, task + ".bddl")
libero_utils.update_env_kwargs(ek, camera_depths=True, camera_names=["agentview", "robot0_eye_in_hand", "birdview"],
                               camera_heights=NAT, camera_widths=NAT, has_offscreen_renderer=True,
                               has_renderer=False, use_camera_obs=True)
env = TASK_MAPPING[ea["problem_name"]](**ek); env.reset()
demos = sorted([k for k in d if k.startswith("demo_")], key=lambda k: int(k.split("_")[1]))
mine = [x for i, x in enumerate(demos) if i % NWORK == WORKER]
cap = int(os.environ.get("MAX_DEMOS", "0"))
if cap > 0: mine = mine[:cap]

# --- topdown-holey first-frame (PM_TOPDOWN_PITCH set). Uses the SHARED geom.project_visible_agentview
# (byte-identical to eval _render_topdown_holey_image): gray-127 fill, depth-sorted z-buffer, iso'd with
# the SAME fixed WS box (WS_CENTER/WS_SCALE) as eval's wsbound center + PM_INPUT_SCALE -> the holey
# first-frame distribution is consistent train<->eval (the only hard constraint). No pytorch3d. ---
# --- birdview-topdown holey first-frame (PM_TOPDOWN_VIEW=birdview). Reproject the agentview-visible
# cloud onto the fixed overhead birdview camera, cropped to the SAME fixed table bbox as the phase0 GT
# (geom.holey_birdview_topdown) -> frame-0 holey aligns pixel-for-pixel with frames 1+ GT. PM iso'd with
# the fixed WS box (== eval wsbound center + PM_INPUT_SCALE). ---
if os.environ.get("PM_TOPDOWN_VIEW", "") == "birdview":
    WS_C = WS_CENTER.reshape(1, 1, 3)
    nw = 0
    for ddemo in mine:
        states = d[ddemo]["states"][()]
        if len(states) < 33: continue
        sid = f"{suite}_{task}_{ddemo.replace('demo_', '')}"; od = f"{OUT}/{sid}"
        if not os.path.isdir(od): continue                      # only annotate episodes that have GT
        env.sim.set_state_from_flattened(states[0]); env.sim.forward()   # FRAME 0 only
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)      # pristine agentview source
        rgb_av, pm_av = geom.render_cam(env, "agentview", NAT, OUTH, OUTW, 0.02, 5.0, "robot0_base")
        pm_av = pm_av.astype(np.float32)
        geom.apply_dist_cap(pm_av, 2.0)
        z_table = geom.z_table_base(env, "robot0_base", True)
        if z_table is not None:
            geom.apply_floor_crop(pm_av, z_table, 0.05)
        rgb_td, pm_td = geom.holey_birdview_topdown(env, rgb_av, pm_av, OUTH, OUTW)
        ff_pm_u8 = geom.iso_u8(pm_td, WS_C, WS_SCALE)           # holey iso-u8 PM (fixed WS box == eval)
        Image.fromarray(rgb_td).save(f"{od}/ff_rgb_topdown.png")
        np.save(f"{od}/ff_pm_topdown.npy", ff_pm_u8)
        _hole = float((rgb_td == 127).all(-1).mean())
        nw += 1
        print(f"[w{WORKER}] {sid} birdview-topdown holey-ff done ({nw}) hole_rate={_hole:.3f}", flush=True)
    print(f"[w{WORKER}] DONE total={nw}", flush=True)
    sys.exit(0)

TD_PITCH_ENV = os.environ.get("PM_TOPDOWN_PITCH", "")
if TD_PITCH_ENV != "":
    TD_PITCH = float(TD_PITCH_ENV)
    WS_C = WS_CENTER.reshape(1, 1, 3)
    nw = 0
    for ddemo in mine:
        states = d[ddemo]["states"][()]
        if len(states) < 33: continue
        sid = f"{suite}_{task}_{ddemo.replace('demo_', '')}"; od = f"{OUT}/{sid}"
        if not os.path.isdir(od): continue                      # only annotate episodes that have GT
        env.sim.set_state_from_flattened(states[0]); env.sim.forward()   # FRAME 0 only
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)      # pristine agentview
        rgb_av, pm_av = geom.render_cam(env, "agentview", NAT, OUTH, OUTW, 0.02, 5.0, "robot0_base")
        pm_av = pm_av.astype(np.float32)
        geom.apply_dist_cap(pm_av, 2.0)
        z_table = geom.z_table_base(env, "robot0_base", True)
        if z_table is not None:
            geom.apply_floor_crop(pm_av, z_table, 0.05)
        rgb_td, pm_td = geom.project_visible_agentview(env, rgb_av, pm_av, yaw=0.0, pitch=TD_PITCH, h0=OUTH, w0=OUTW)
        ff_pm_u8 = geom.iso_u8(pm_td, WS_C, WS_SCALE)           # holey iso-u8 PM (fixed WS box == eval)
        Image.fromarray(rgb_td).save(f"{od}/ff_rgb_topdown.png")
        np.save(f"{od}/ff_pm_topdown.npy", ff_pm_u8)
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)
        _hole = float((rgb_td == 127).all(-1).mean())
        nw += 1
        print(f"[w{WORKER}] {sid} topdown holey-first-frame done ({nw}) hole_rate={_hole:.3f}", flush=True)
    print(f"[w{WORKER}] DONE total={nw}", flush=True)
    sys.exit(0)

def render_av():
    rep = env.sim.render(camera_name="agentview", width=NAT, height=NAT, depth=True)
    rgb = np.flipud(rep[0]).astype(np.uint8)
    dep = cu.get_real_depth_map(env.sim, np.flipud(rep[1])[..., None])[..., 0]
    K = cu.get_camera_intrinsic_matrix(env.sim, "agentview", NAT, NAT)
    w2c = np.linalg.inv(cu.get_camera_extrinsic_matrix(env.sim, "agentview"))
    return rgb, dep, K, w2c

def reproject(feat_img, dep, Ks, w2cs):
    K = torch.tensor(np.stack(Ks), dtype=torch.float32); w2c = torch.tensor(np.stack(w2cs), dtype=torch.float32)
    depth = torch.tensor(dep, dtype=torch.float32)[None, None]
    img = torch.tensor(feat_img, dtype=torch.float32).permute(2, 0, 1)[None]
    with torch.no_grad():
        hol, _ = point_rendering(K=K, w2cs=w2c, depth=depth, image=img, raster_settings=RS,
                                 device="cuda", background_color=[0, 0, 0], sobel_threshold=0.35)
    return (((hol + 1) / 2) * 255).clamp(0, 255).byte().cpu().numpy().transpose(0, 2, 3, 1)

rs = lambda a, n=False: cv2.resize(a, (OUTW, OUTH), interpolation=cv2.INTER_NEAREST if n else cv2.INTER_AREA)
nw = 0
for ddemo in mine:
    states = d[ddemo]["states"][()]
    if len(states) < 33: continue
    sid = f"{suite}_{task}_{ddemo.replace('demo_', '')}"; od = f"{OUT}/{sid}"
    if not os.path.isdir(od): continue                          # only annotate episodes that have GT
    env.sim.set_state_from_flattened(states[0]); env.sim.forward()   # FRAME 0 only
    geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)
    s_rgb, s_dep, s_K, s_w2c = render_av()
    _, s_pm = geom.render_cam(env, "agentview", NAT, NAT, NAT, base_body="robot0_base")
    s_pm_iso = iso_u8(s_pm).astype(np.float32) / 127.5 - 1.0
    Ks, w2cs = [s_K], [s_w2c]
    for i in ORBIT:
        geom._apply_cam_angle(env, "agentview", yaw=YAWS[i], pitch=0.0)
        Ks.append(cu.get_camera_intrinsic_matrix(env.sim, "agentview", NAT, NAT))
        w2cs.append(np.linalg.inv(cu.get_camera_extrinsic_matrix(env.sim, "agentview")))
    hol_rgb = reproject(s_rgb.astype(np.float32) / 127.5 - 1.0, s_dep, Ks, w2cs)   # idx0=src, 1..4=orbit
    hol_pm = reproject(s_pm_iso, s_dep, Ks, w2cs)
    geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)
    for j, i in enumerate(ORBIT):
        t = f"av_y{i}"
        Image.fromarray(rs(hol_rgb[1 + j])).save(f"{od}/ff_rgb_{t}.png")
        np.save(f"{od}/ff_pm_{t}.npy", rs(hol_pm[1 + j], n=True))   # holey iso-u8 PM (frame 0)
    nw += 1
    print(f"[w{WORKER}] {sid} holey-first-frame done ({nw})", flush=True)
print(f"[w{WORKER}] DONE total={nw}", flush=True)
