import json
import inspect
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import hydra
import numpy as np
import torch
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from PIL import Image
from tqdm import tqdm

# try:
#     import rootutils

#     rootutils.setup_root(__file__, indicator=".python-version", pythonpath=True)
# except ModuleNotFoundError:
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero.libero_utils import (
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    quat2axisangle,
    save_prediction_video,
    save_rollout_video,
)
from geoalign_wam.datasets.lerobot.processors.geoalign_wam_processor import GeoAlignWAMProcessor
from geoalign_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from geoalign_wam.utils.pytorch_utils import set_global_seed
from geoalign_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from libero.libero import benchmark
from action_ensembler import ActionEnsembler

# ---- 4D dual-stream eval: shared pointmap geometry (== phase0/training data gen, zero skew) ----
sys.path.insert(0, str(project_root / "data_preparation" / "common"))
import pointmap_geom as geom  # noqa: E402
_PM_CAMS = ["agentview", "robot0_eye_in_hand"]
_PM_NAT = 256
_PM_DEPTH_LO, _PM_DEPTH_HI = 0.02, 5.0
_PM_BASE_BODY = "robot0_base"
_PM_DIST_CAP = 2.0
_PM_Z_FLOOR_MARGIN = 0.05

# ---- 5view holey: PyTorch3D splat reprojection, BYTE-ALIGNED with phase1 data gen. ----
# The default numpy single-pixel scatter (geom.project_visible_agentview) produced SPARSE grid-dot
# holes from a floor-cropped 224 source, while training (phase1) used PyTorch3D point_rendering
# (radius=0.008, ppp=8) on a RAW 256 source -> dense holes. That train/eval mismatch on the only
# conditioning frame (frame 0) collapsed closed-loop side-view inpainting. HOLEY_SPLAT=1 (default)
# reproduces phase1 exactly; HOLEY_SPLAT=0 reverts to the old numpy scatter for A/B.
from robosuite.utils import camera_utils as _cu  # noqa: E402
_UNI3C_DIR = os.environ.get("UNI3C_DIR", str(project_root / "third_party" / "Uni3C"))
_PR_CACHE = {}
def _get_point_rendering():
    if "fn" not in _PR_CACHE:
        if _UNI3C_DIR not in sys.path:
            sys.path.insert(0, _UNI3C_DIR)
        from src.pointcloud import point_rendering as _pr  # noqa: E402
        from pytorch3d.renderer import PointsRasterizationSettings as _RSset  # noqa: E402
        _PR_CACHE["fn"] = _pr
        _PR_CACHE["rs"] = _RSset(image_size=(_PM_NAT, _PM_NAT), radius=0.008, points_per_pixel=8)
    return _PR_CACHE["fn"], _PR_CACHE["rs"]


def _render_4d_image(env, h0, w0, scale, *, skip_wrist_floor_crop=False):
    """Build 4D dual-stream image [RGB_av|RGB_eih|PM_av|PM_eih] (H x 4W u8) from current env state,
    via shared pointmap_geom (== phase0/training). Reused for BOTH model obs and GT-future viz (zero skew).
    PM iso: per-frame center (joint over both cams) + fixed `scale`."""
    if env is None:
        raise ValueError("_render_4d_image requires `env`.")
    z_table = geom.z_table_base(env, _PM_BASE_BODY, True)
    rgb_list = []
    pm_raw = {}
    for _cam in _PM_CAMS:
        _rgb, _pm = geom.render_cam(env, _cam, _PM_NAT, h0, w0, _PM_DEPTH_LO, _PM_DEPTH_HI, _PM_BASE_BODY)
        rgb_list.append(_rgb)
        pm_raw[_cam] = _pm.astype(np.float32)
    for _cam in _PM_CAMS:
        geom.apply_dist_cap(pm_raw[_cam], _PM_DIST_CAP)
        # Spatial phase0 wrist PM is effectively dense; goal/10 wrist PM can be floor-cropped.
        # Keep this skip suite-gated at call sites so non-spatial eval stays aligned with training data.
        if z_table is not None and not (skip_wrist_floor_crop and "eye_in_hand" in _cam):
            geom.apply_floor_crop(pm_raw[_cam], z_table, _PM_Z_FLOOR_MARGIN)
    _allpm = np.concatenate([pm_raw[_c].reshape(-1, 3) for _c in _PM_CAMS], axis=0)
    if not np.isfinite(_allpm).any():
        raise ValueError("4D: all-NaN pointmap at this step.")
    # center 方法: minmax(原)/pctl/wsbound(GPT固定盒中点)/dynamic(盒内bbox中点,相机无关)
    _cmode = os.environ.get("PM_CENTER_MODE", "minmax")
    _WSMIN = np.array([float(x) for x in os.environ.get("PM_WS_MIN", "-0.002,-0.375,-0.062").split(",")])
    _WSMAX = np.array([float(x) for x in os.environ.get("PM_WS_MAX", "0.996,0.448,0.444").split(",")])
    if _cmode == "wsbound":
        _center = ((_WSMIN + _WSMAX) / 2.0).reshape(1, 1, 3)
    elif _cmode == "dynamic":
        _fin = _allpm[np.isfinite(_allpm).all(1)]
        _inb = _fin[(_fin >= _WSMIN).all(1) & (_fin <= _WSMAX).all(1)]
        if len(_inb) > 50:
            _center = ((_inb.min(0) + _inb.max(0)) / 2.0).reshape(1, 1, 3)
        else:
            _center = ((_WSMIN + _WSMAX) / 2.0).reshape(1, 1, 3)
    elif _cmode == "pctl":
        _plo = float(os.environ.get("PM_CENTER_PLO", "2")); _phi = float(os.environ.get("PM_CENTER_PHI", "98"))
        _center = ((np.nanpercentile(_allpm, _plo, axis=0) + np.nanpercentile(_allpm, _phi, axis=0)) / 2.0).reshape(1, 1, 3)
    else:
        _center = ((np.nanmin(_allpm, axis=0) + np.nanmax(_allpm, axis=0)) / 2.0).reshape(1, 1, 3)
    # === PM_FIXED_CENTER (A/B 拆解): zoom 时几何照旧, 但 center 改用正常相机(zoom=0)的值,
    # 摁住归一化漂移 B, 只留纯视角 A. 仅 zoom>0 时生效. ===
    _zb = os.environ.get("CAM_ZOOM_BACK", "")
    if os.environ.get("PM_FIXED_CENTER", "0") == "1" and _zb not in ("", "0", "0.0"):
        try:
            os.environ["CAM_ZOOM_BACK"] = "0"
            _pm_n = []
            for _cam in _PM_CAMS:
                _, _pn = geom.render_cam(env, _cam, _PM_NAT, h0, w0, _PM_DEPTH_LO, _PM_DEPTH_HI, _PM_BASE_BODY)
                _pn = _pn.astype(np.float32)
                geom.apply_dist_cap(_pn, _PM_DIST_CAP)
                if z_table is not None and not (skip_wrist_floor_crop and "eye_in_hand" in _cam):
                    geom.apply_floor_crop(_pn, z_table, _PM_Z_FLOOR_MARGIN)
                _pm_n.append(_pn.reshape(-1, 3))
            _alln = np.concatenate(_pm_n, axis=0)
            _center = ((np.nanmin(_alln, axis=0) + np.nanmax(_alln, axis=0)) / 2.0).reshape(1, 1, 3)
        finally:
            os.environ["CAM_ZOOM_BACK"] = _zb
            geom._apply_cam_zoom_back(env, "agentview")  # 相机拨回拉远位
    pm_list = [geom.iso_u8(pm_raw[_c], _center, scale) for _c in _PM_CAMS]
    return np.concatenate(rgb_list + pm_list, axis=1)



def _pm_center_from_all(_allpm: np.ndarray) -> np.ndarray:
    _cmode = os.environ.get("PM_CENTER_MODE", "minmax")
    _WSMIN = np.array([float(x) for x in os.environ.get("PM_WS_MIN", "-0.002,-0.375,-0.062").split(",")])
    _WSMAX = np.array([float(x) for x in os.environ.get("PM_WS_MAX", "0.996,0.448,0.444").split(",")])
    if _cmode == "wsbound":
        return ((_WSMIN + _WSMAX) / 2.0).reshape(1, 1, 3)
    if _cmode == "dynamic":
        _fin = _allpm[np.isfinite(_allpm).all(1)]
        _inb = _fin[(_fin >= _WSMIN).all(1) & (_fin <= _WSMAX).all(1)]
        if len(_inb) > 50:
            return ((_inb.min(0) + _inb.max(0)) / 2.0).reshape(1, 1, 3)
        return ((_WSMIN + _WSMAX) / 2.0).reshape(1, 1, 3)
    if _cmode == "pctl":
        _plo = float(os.environ.get("PM_CENTER_PLO", "2"))
        _phi = float(os.environ.get("PM_CENTER_PHI", "98"))
        return ((np.nanpercentile(_allpm, _plo, axis=0) + np.nanpercentile(_allpm, _phi, axis=0)) / 2.0).reshape(1, 1, 3)
    return ((np.nanmin(_allpm, axis=0) + np.nanmax(_allpm, axis=0)) / 2.0).reshape(1, 1, 3)


def _project_visible_agentview(env, rgb_src, pm_src, yaw, pitch, h0, w0):
    """Pitch-aware holey reprojection. Thin wrapper over geom.project_visible_agentview (the
    single source of truth shared with phase1 data gen). Used by both the 5view (pitch=PM_ORBIT_PITCH)
    and topdown (pitch=PM_TOPDOWN_PITCH) eval renderers."""
    return geom.project_visible_agentview(env, rgb_src, pm_src, yaw, pitch, h0, w0, _PM_BASE_BODY)


def _project_visible_agentview_to_yaw(env, rgb_src, pm_src, yaw, h0, w0):
    """5view back-compat shim: pitch from PM_ORBIT_PITCH env (byte-identical to prior behavior)."""
    return _project_visible_agentview(env, rgb_src, pm_src, yaw, float(os.environ.get("PM_ORBIT_PITCH", "0")), h0, w0)


def _render_av_256_splat_src(env):
    """Center agentview raw render = splat source (BYTE-IDENTICAL to phase1 render_av()):
    rgb u8 [NAT,NAT,3], metric depth [NAT,NAT], opencv K [3,3], opencv w2c [4,4]."""
    rep = env.sim.render(camera_name="agentview", width=_PM_NAT, height=_PM_NAT, depth=True)
    rgb = np.flipud(rep[0]).astype(np.uint8)
    dep = _cu.get_real_depth_map(env.sim, np.flipud(rep[1])[..., None])[..., 0]
    K = _cu.get_camera_intrinsic_matrix(env.sim, "agentview", _PM_NAT, _PM_NAT)
    w2c = np.linalg.inv(_cu.get_camera_extrinsic_matrix(env.sim, "agentview"))
    return rgb, dep, K, w2c


def _reproject_splat(feat_img, dep, Ks, w2cs):
    """== phase1 reproject(): PyTorch3D point_rendering splat (radius 0.008, ppp 8).
    feat_img [H,W,3] in [-1,1], dep [H,W] metric, Ks/w2cs lists -> u8 [F,H,W,3] (idx0=src)."""
    pr, rs = _get_point_rendering()
    K = torch.tensor(np.stack(Ks), dtype=torch.float32)
    w2c = torch.tensor(np.stack(w2cs), dtype=torch.float32)
    depth = torch.tensor(dep, dtype=torch.float32)[None, None]
    img = torch.tensor(feat_img, dtype=torch.float32).permute(2, 0, 1)[None]
    with torch.no_grad():
        hol, _ = pr(K=K, w2cs=w2c, depth=depth, image=img, raster_settings=rs,
                    device="cuda", background_color=[0, 0, 0], sobel_threshold=0.35)
    return (((hol + 1) / 2) * 255).clamp(0, 255).byte().cpu().numpy().transpose(0, 2, 3, 1)


def _render_5view_holey_image_splat(env, h0, w0, scale, *, skip_wrist_floor_crop=False):
    """5view holey canvas, ALIGNED with phase1: orbit rows = PyTorch3D splat of the RAW (un-cropped)
    256 center cloud (dense, == training distribution). av_y2(center)+eih = real renders (== phase0)."""
    import cv2
    yaws = [float(x) for x in os.environ.get("PM_ORBIT_YAWS", "-60,-30,0,30,60").split(",") if x.strip()]
    if len(yaws) != 5:
        raise ValueError(f"5view eval expects exactly 5 PM_ORBIT_YAWS, got {yaws}")
    pitch = float(os.environ.get("PM_ORBIT_PITCH", "0"))
    z_table = geom.z_table_base(env, _PM_BASE_BODY, True)
    try:
        # --- splat source: RAW 256 center render (NO dist-cap / NO floor-crop, == phase1) ---
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)
        s_rgb, s_dep, s_K, s_w2c = _render_av_256_splat_src(env)
        _, s_pm = geom.render_cam(env, "agentview", _PM_NAT, _PM_NAT, _PM_NAT, _PM_DEPTH_LO, _PM_DEPTH_HI, _PM_BASE_BODY)
        s_pm = s_pm.astype(np.float32)
        _wsc = _pm_center_from_all(s_pm.reshape(-1, 3))          # PM_CENTER_MODE=wsbound -> fixed WS center (== phase1)
        s_pm_iso = (geom.iso_u8(s_pm, _wsc, scale).astype(np.float32) / 127.5) - 1.0
        s_rgb_norm = s_rgb.astype(np.float32) / 127.5 - 1.0
        # --- orbit cameras (non-zero yaws) reprojected from the source cloud via splat ---
        orbit_yaws = [y for y in yaws if abs(y) >= 1e-6]
        Ks, w2cs = [s_K], [s_w2c]
        for y in orbit_yaws:
            geom._apply_cam_angle(env, "agentview", yaw=float(y), pitch=pitch)
            Ks.append(_cu.get_camera_intrinsic_matrix(env.sim, "agentview", _PM_NAT, _PM_NAT))
            w2cs.append(np.linalg.inv(_cu.get_camera_extrinsic_matrix(env.sim, "agentview")))
        hol_rgb = _reproject_splat(s_rgb_norm, s_dep, Ks, w2cs)   # [1+n, NAT, NAT, 3] u8
        hol_pm = _reproject_splat(s_pm_iso, s_dep, Ks, w2cs)
        orbit_rgb = {y: cv2.resize(hol_rgb[1 + j], (w0, h0), interpolation=cv2.INTER_AREA) for j, y in enumerate(orbit_yaws)}
        orbit_pm = {y: cv2.resize(hol_pm[1 + j], (w0, h0), interpolation=cv2.INTER_NEAREST) for j, y in enumerate(orbit_yaws)}
        # --- real center (av_y2) + wrist (eih), iso'd with the same fixed WS box (== phase0) ---
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)
        rgb_center, pm_center = geom.render_cam(env, "agentview", _PM_NAT, h0, w0, _PM_DEPTH_LO, _PM_DEPTH_HI, _PM_BASE_BODY)
        pm_center = pm_center.astype(np.float32); geom.apply_dist_cap(pm_center, _PM_DIST_CAP)
        if z_table is not None:
            geom.apply_floor_crop(pm_center, z_table, _PM_Z_FLOOR_MARGIN)
        rgb_wrist, pm_wrist = geom.render_cam(env, "robot0_eye_in_hand", _PM_NAT, h0, w0, _PM_DEPTH_LO, _PM_DEPTH_HI, _PM_BASE_BODY)
        pm_wrist = pm_wrist.astype(np.float32); geom.apply_dist_cap(pm_wrist, _PM_DIST_CAP)
        if z_table is not None and not skip_wrist_floor_crop:
            geom.apply_floor_crop(pm_wrist, z_table, _PM_Z_FLOOR_MARGIN)
        _center = _pm_center_from_all(np.concatenate([pm_center.reshape(-1, 3), pm_wrist.reshape(-1, 3)], axis=0))
        pm_center_u8 = geom.iso_u8(pm_center, _center, scale)
        pm_wrist_u8 = geom.iso_u8(pm_wrist, _center, scale)
        # --- assemble rows in yaw order + wrist (== grid row order) ---
        rows = []
        for y in yaws:
            if abs(y) < 1e-6:
                rows.append(np.concatenate([rgb_center, pm_center_u8], axis=1))
            else:
                rows.append(np.concatenate([orbit_rgb[y], orbit_pm[y]], axis=1))
        rows.append(np.concatenate([rgb_wrist, pm_wrist_u8], axis=1))
        return np.concatenate(rows, axis=0)
    finally:
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)


def _render_5view_holey_image(env, h0, w0, scale, *, skip_wrist_floor_crop=False):
    """Build the 5-view LoRA eval canvas from real current observations only.

    Rows are av_y0..av_y4 + eye_in_hand, each [RGB | PM]. av_y2 and wrist are real
    current renders. Other agentview rows are sparse reprojections of the visible
    center agentview point cloud, so closed-loop eval does not reveal hidden views.

    HOLEY_SPLAT=1 (default): orbit rows via PyTorch3D splat ALIGNED with phase1 training.
    HOLEY_SPLAT=0: legacy numpy single-pixel scatter (OOD vs training; kept for A/B only).
    """
    if env is None:
        raise ValueError("_render_5view_holey_image requires `env`.")
    if os.environ.get("HOLEY_SPLAT", "1") == "1":
        return _render_5view_holey_image_splat(env, h0, w0, scale, skip_wrist_floor_crop=skip_wrist_floor_crop)
    yaws = [float(x) for x in os.environ.get("PM_ORBIT_YAWS", "-60,-30,0,30,60").split(",") if x.strip()]
    if len(yaws) != 5:
        raise ValueError(f"5view eval expects exactly 5 PM_ORBIT_YAWS, got {yaws}")

    z_table = geom.z_table_base(env, _PM_BASE_BODY, True)
    try:
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)
        rgb_center, pm_center = geom.render_cam(env, "agentview", _PM_NAT, h0, w0, _PM_DEPTH_LO, _PM_DEPTH_HI, _PM_BASE_BODY)
        pm_center = pm_center.astype(np.float32)
        geom.apply_dist_cap(pm_center, _PM_DIST_CAP)
        if z_table is not None:
            geom.apply_floor_crop(pm_center, z_table, _PM_Z_FLOOR_MARGIN)

        rgb_rows = []
        pm_rows = []
        for yaw in yaws:
            if abs(float(yaw)) < 1e-6:
                rgb_y = rgb_center.copy()
                pm_y = pm_center.copy()
            else:
                rgb_y, pm_y = _project_visible_agentview_to_yaw(env, rgb_center, pm_center, yaw, h0, w0)
            rgb_rows.append(rgb_y)
            pm_rows.append(pm_y.astype(np.float32))

        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)
        rgb_wrist, pm_wrist = geom.render_cam(env, "robot0_eye_in_hand", _PM_NAT, h0, w0, _PM_DEPTH_LO, _PM_DEPTH_HI, _PM_BASE_BODY)
        pm_wrist = pm_wrist.astype(np.float32)
        geom.apply_dist_cap(pm_wrist, _PM_DIST_CAP)
        if z_table is not None and not skip_wrist_floor_crop:
            geom.apply_floor_crop(pm_wrist, z_table, _PM_Z_FLOOR_MARGIN)
        rgb_rows.append(rgb_wrist)
        pm_rows.append(pm_wrist)

        _allpm = np.concatenate([pm.reshape(-1, 3) for pm in pm_rows], axis=0)
        if not np.isfinite(_allpm).any():
            raise ValueError("5view: all-NaN pointmap at this step.")
        _center = _pm_center_from_all(_allpm)
        pm_u8_rows = [geom.iso_u8(pm, _center, scale) for pm in pm_rows]
        return np.concatenate([np.concatenate([rgb, pm_u8], axis=1) for rgb, pm_u8 in zip(rgb_rows, pm_u8_rows)], axis=0)
    finally:
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)


def _render_topdown_holey_image(env, h0, w0, scale, *, skip_wrist_floor_crop=False, topdown_gt=False):
    """Build the topdown-holey LoRA eval canvas (3 stripes, 672x448) from real current obs only.

    Rows = [agentview (real), eye_in_hand (real), topdown (HOLEY)], each [RGB | PM]. agentview and
    wrist are real current renders; the topdown row is a sparse reprojection of the visible center
    agentview point cloud onto a yaw=0/pitch=PM_TOPDOWN_PITCH pose (gray-127 holes), so closed-loop
    eval reveals no hidden geometry. Geometry/fill are identical to phase1 data gen (both call
    geom.project_visible_agentview) — the only hard consistency constraint.
    """
    if env is None:
        raise ValueError("_render_topdown_holey_image requires `env`.")
    td_pitch = float(os.environ.get("PM_TOPDOWN_PITCH", "-90"))
    z_table = geom.z_table_base(env, _PM_BASE_BODY, True)
    try:
        # stripe-0: agentview (real, pristine pose)
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)
        rgb_av, pm_av = geom.render_cam(env, "agentview", _PM_NAT, h0, w0, _PM_DEPTH_LO, _PM_DEPTH_HI, _PM_BASE_BODY)
        pm_av = pm_av.astype(np.float32)
        geom.apply_dist_cap(pm_av, _PM_DIST_CAP)
        if z_table is not None:
            geom.apply_floor_crop(pm_av, z_table, _PM_Z_FLOOR_MARGIN)

        # stripe-2: topdown (holey). Default = overhead birdview cropped to the fixed table bbox
        # (geom.holey_birdview_topdown == phase0/phase1 data gen). PM_TOPDOWN_VIEW=agentview_pitch reverts
        # to the legacy agentview-orbit reprojection for A/B.
        if topdown_gt:
            # GT-future viz: REAL birdview topdown (what the model is trained to predict from frame-1 on)
            rgb_td, pm_td = geom.render_birdview_topdown(env, h0, w0, _PM_BASE_BODY)
        elif os.environ.get("PM_TOPDOWN_VIEW", "birdview") == "birdview":
            rgb_td, pm_td = geom.holey_birdview_topdown(env, rgb_av, pm_av, h0, w0)
        else:
            rgb_td, pm_td = _project_visible_agentview(env, rgb_av, pm_av, yaw=0.0, pitch=td_pitch, h0=h0, w0=w0)

        # stripe-1: eye_in_hand (real)
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)
        rgb_eih, pm_eih = geom.render_cam(env, "robot0_eye_in_hand", _PM_NAT, h0, w0, _PM_DEPTH_LO, _PM_DEPTH_HI, _PM_BASE_BODY)
        pm_eih = pm_eih.astype(np.float32)
        geom.apply_dist_cap(pm_eih, _PM_DIST_CAP)
        if z_table is not None and not skip_wrist_floor_crop:
            geom.apply_floor_crop(pm_eih, z_table, _PM_Z_FLOOR_MARGIN)

        rgb_rows = [rgb_av, rgb_eih, rgb_td]               # order == config image-key order
        pm_rows = [pm_av, pm_eih, pm_td.astype(np.float32)]
        _allpm = np.concatenate([pm.reshape(-1, 3) for pm in pm_rows], axis=0)
        if not np.isfinite(_allpm).any():
            raise ValueError("topdown: all-NaN pointmap at this step.")
        _center = _pm_center_from_all(_allpm)
        pm_u8_rows = [geom.iso_u8(pm, _center, scale) for pm in pm_rows]
        return np.concatenate([np.concatenate([rgb, pm_u8], axis=1) for rgb, pm_u8 in zip(rgb_rows, pm_u8_rows)], axis=0)
    finally:
        geom._apply_cam_angle(env, "agentview", yaw=0.0, pitch=0.0)


OmegaConf.register_new_resolver("eval", eval)
OmegaConf.register_new_resolver("max", lambda x: max(x))
OmegaConf.register_new_resolver("split", lambda s, idx: s.split("/")[int(idx)])

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_eval_device(cfg: DictConfig) -> str:
    eval_device = cfg.EVALUATION.get("device")
    if eval_device is not None:
        return str(eval_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    candidates: list[Path] = []

    if explicit is not None:
        candidates.append(Path(os.path.expanduser(os.path.expandvars(str(explicit)))))

    ckpt = Path(os.path.expanduser(os.path.expandvars(str(cfg.ckpt))))
    for parent in list(ckpt.parents)[:4]:
        candidates.append(parent / "dataset_stats.json")

    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved

    msg = (
        "Failed to locate dataset_stats.json. Tried explicit "
        "EVALUATION.dataset_stats_path and checkpoint parent directories. "
        "Please pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )
    raise FileNotFoundError(msg)


_DEFAULT_ACTION_DIT_PRETRAINED_PATH = "checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt"


def _force_base_load_for_lora_ckpt(cfg: DictConfig) -> None:
    """A `.lora.pt` checkpoint stores ONLY trainable tensors (LoRA adapter + demb +
    action_expert + proprio), NOT the frozen pretrained video/action DiT backbones
    (see geoalign_wam.lora_utils.save_lora_checkpoint). The eval-config default
    `model.skip_dit_load_from_pretrain=true` assumes a FULL checkpoint will override the
    random DiT init -- which is FALSE for a `.lora.pt`: it would leave a RANDOM video
    backbone and only patch the LoRA adapter on top, silently breaking closed-loop eval
    (~0% success). So when the checkpoint is a `.lora.pt`, force the base pretrained DiTs
    to load -- matching how the LoRA was trained. MUST be called BEFORE
    instantiate(cfg.model, ...).
    """
    ckpt = cfg.get("ckpt", None)
    if ckpt is None or not str(ckpt).endswith(".lora.pt") or "model" not in cfg:
        return
    with open_dict(cfg):
        if bool(cfg.model.get("skip_dit_load_from_pretrain", False)):
            cfg.model.skip_dit_load_from_pretrain = False
            logging.warning(
                "[lora-eval] ckpt is .lora.pt -> forcing model.skip_dit_load_from_pretrain=False "
                "(a LoRA ckpt has no base backbone; otherwise the video DiT stays RANDOM)."
            )
        adp = cfg.model.get("action_dit_pretrained_path", None)
        if adp in (None, "null", ""):
            path = os.environ.get("ACTION_DIT_PRETRAINED_PATH", _DEFAULT_ACTION_DIT_PRETRAINED_PATH)
            cfg.model.action_dit_pretrained_path = path
            logging.warning(
                "[lora-eval] ckpt is .lora.pt -> restoring model.action_dit_pretrained_path=%s", path
            )


def _load_model_checkpoint(model: torch.nn.Module, ckpt: str) -> None:
    if str(ckpt).endswith(".lora.pt"):
        from geoalign_wam import lora_utils
        lora_utils.load_lora_checkpoint(model, str(ckpt))
        logging.info("Loaded LoRA checkpoint (inject + adapter/extras): %s", ckpt)
    else:
        model.load_checkpoint(ckpt)
        logging.info("Loaded checkpoint via model.load_checkpoint: %s", ckpt)
    return

    # deprecated legacy checkpoint loading
    payload = torch.load(ckpt, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Legacy checkpoint payload must be dict, got: {type(payload)}")

    if "mot" in payload and hasattr(model, "mot"):
        missing, unexpected = model.mot.load_state_dict(payload["mot"], strict=False)
        logging.warning(
            "Loaded fallback `mot` state_dict with strict=False. Missing=%d Unexpected=%d",
            len(missing),
            len(unexpected),
        )
        return

    state_dict = None
    for key in ("model_state_dict", "state_dict", "model"):
        value = payload.get(key)
        if isinstance(value, dict):
            state_dict = value
            break
    if state_dict is None and all(torch.is_tensor(v) for v in payload.values()):
        state_dict = payload
    if state_dict is None:
        raise ValueError(f"Cannot parse legacy checkpoint keys from: {ckpt}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logging.warning(
        "Loaded fallback model state_dict with strict=False. Missing=%d Unexpected=%d",
        len(missing),
        len(unexpected),
    )


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def _normalize_proprio(
    proprio: np.ndarray,
    processor: GeoAlignWAMProcessor,
) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged state key in shape_meta['state']."
        )
    state_key = state_meta[0]["key"]

    state_batch = {"state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    return state_batch["state"][state_key]


def _obs_to_model_input(
    obs: dict,
    cfg: DictConfig,
    processor: GeoAlignWAMProcessor,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
    env=None,
):
    imgs = get_libero_image(obs)
    image_meta = processor.shape_meta["images"]
    if len(image_meta) < int(processor.num_output_cameras):
        raise ValueError(
            f"shape_meta.images has {len(image_meta)} entries, "
            f"but num_output_cameras={processor.num_output_cameras}."
        )

    def _meta_to_hw(meta: dict, camera_idx: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(f"shape_meta.images[{camera_idx}].shape must be [C,H,W], got {shape}")
        return int(shape[1]), int(shape[2])

    concatenation = cfg.data.train.get("concat_multi_camera", "horizontal")
    num_cameras = processor.num_output_cameras
    if num_cameras == 1:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        rgb = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
    elif num_cameras == 2:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        wrist_h, wrist_w = _meta_to_hw(image_meta[1], camera_idx=1)
        primary = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
        wrist = _center_crop_resize(imgs["wrist_image"], width=wrist_w, height=wrist_h)
        if concatenation == "horizontal":
            rgb = np.concatenate([primary, wrist], axis=1)
        elif concatenation == "vertical":
            rgb = np.concatenate([primary, wrist], axis=0)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    elif num_cameras == 4:
        # 4D dual-stream obs: [RGB_av | RGB_eih | PM_av | PM_eih] = H x 4W, via shared pointmap_geom (== phase0/training).
        if env is None:
            raise ValueError("num_output_cameras==4 (4D) requires `env` passed to _obs_to_model_input.")
        h0, w0 = _meta_to_hw(image_meta[0], camera_idx=0)
        _scale = float(os.environ.get("PM_INPUT_SCALE") or cfg.EVALUATION.get("pm_input_scale", 0.6))
        _skip_wrist_crop = (
            str(cfg.EVALUATION.get("task_suite_name", "")) == "libero_spatial"
            and bool(cfg.EVALUATION.get("skip_wrist_floor_crop", False))
        )
        rgb = _render_4d_image(env, h0, w0, _scale, skip_wrist_floor_crop=_skip_wrist_crop)
    elif num_cameras == 12:
        # 5-view LoRA closed-loop obs: one real center agentview + real wrist; side rows are holey reprojections.
        if env is None:
            raise ValueError("num_output_cameras==12 (5view) requires `env` passed to _obs_to_model_input.")
        if concatenation != "grid":
            raise ValueError(f"5view eval expects concat_multi_camera='grid', got {concatenation}")
        h0, w0 = _meta_to_hw(image_meta[0], camera_idx=0)
        _scale = float(os.environ.get("PM_INPUT_SCALE") or cfg.EVALUATION.get("pm_input_scale", 0.6))
        _skip_wrist_crop = (
            str(cfg.EVALUATION.get("task_suite_name", "")) == "libero_spatial"
            and bool(cfg.EVALUATION.get("skip_wrist_floor_crop", False))
        )
        rgb = _render_5view_holey_image(env, h0, w0, _scale, skip_wrist_floor_crop=_skip_wrist_crop)
    elif num_cameras == 6:
        # topdown-holey LoRA closed-loop obs: real agentview + real wrist + one holey top-down stripe.
        if env is None:
            raise ValueError("num_output_cameras==6 (topdown) requires `env` passed to _obs_to_model_input.")
        if concatenation != "grid":
            raise ValueError(f"topdown eval expects concat_multi_camera='grid', got {concatenation}")
        h0, w0 = _meta_to_hw(image_meta[0], camera_idx=0)
        _scale = float(os.environ.get("PM_INPUT_SCALE") or cfg.EVALUATION.get("pm_input_scale", 0.6))
        _skip_wrist_crop = (
            str(cfg.EVALUATION.get("task_suite_name", "")) == "libero_spatial"
            and bool(cfg.EVALUATION.get("skip_wrist_floor_crop", False))
        )
        rgb = _render_topdown_holey_image(env, h0, w0, _scale, skip_wrist_floor_crop=_skip_wrist_crop)
    else:
        raise ValueError(f"LIBERO eval supports num_output_cameras in [1, 2, 4, 6, 12], got {num_cameras}.")

    actual_h, actual_w = int(rgb.shape[0]), int(rgb.shape[1])
    expected_h, expected_w = int(height), int(width)
    image_shapes = [meta["shape"] for meta in image_meta]
    assert actual_h == expected_h and actual_w == expected_w, (
        "Input image size mismatch after per-camera resize + concat: "
        f"got (H,W)=({actual_h},{actual_w}), expected (H,W)=({expected_h},{expected_w}) "
        f"from data.train.video_size={[expected_h, expected_w]}; "
        f"shape_meta.images={image_shapes}, concat_multi_camera={concatenation}."
    )

    if os.environ.get("DUMP_CANVAS") == "1":
        dump_dir = Path(os.environ.get("GEOALIGN_OUTPUT_ROOT", "./outputs"))
        dump_dir.mkdir(parents=True, exist_ok=True)
        dump_file = dump_dir / "eval_canvas.npy"
        if not dump_file.exists():
            np.save(dump_file, rgb)
            print("[DUMP] canvas", rgb.shape, flush=True)
    x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    x = x * (2.0 / 255.0) - 1.0

    proprio = _normalize_proprio(_extract_sim_state(obs), processor)

    return x, proprio, imgs


def _extract_sim_state(obs: dict) -> np.ndarray:
    """Build simulator state from current observation.

    This is used as proprio input for model inference.
    """
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return state


def _denormalize_action(action: torch.Tensor, processor: GeoAlignWAMProcessor) -> np.ndarray:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action tensor [B, T, D], got {tuple(action.shape)}")

    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged action key in shape_meta['action']."
        )

    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    action = action.to(dtype=torch.float32, device="cpu")
    denorm = normalizer.backward(action)
    return denorm.numpy()


def _get_num_video_frames(cfg: DictConfig) -> int:
    return (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1


def _validate_visualize_future_video_cfg(cfg: DictConfig) -> None:
    if not bool(cfg.EVALUATION.get("visualize_future_video", False)):
        return

    action_conditioned = cfg.model.video_dit_config.get("action_conditioned", None)
    if action_conditioned is not False:
        raise ValueError(
            "EVALUATION.visualize_future_video=true requires "
            "model.video_dit_config.action_conditioned=false."
        )


def _select_predicted_future_frames(pred_video: list[Image.Image], cfg: DictConfig) -> list[Image.Image]:
    if len(pred_video) == 0:
        raise ValueError("`infer_joint` returned an empty predicted video.")

    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    keep_frames = 1 + num_future_frames
    return list(pred_video[:keep_frames])


def _get_future_frame_capture_steps(cfg: DictConfig) -> list[int]:
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    return [step_idx * action_video_freq_ratio for step_idx in range(num_future_frames + 1)]


def _frame_to_rgb_array(frame: Any) -> np.ndarray:
    if isinstance(frame, dict):
        images = []
        for value in frame.values():
            value_array = np.array(value) if isinstance(value, Image.Image) else np.array(value, copy=True)
            images.append(value_array)
        return np.concatenate(images, axis=1)
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"))
    return np.array(frame, copy=True)


def _compute_clip_mean_psnr(
    gt_frames: list[Any],
    pred_frames: list[Any],
    eps: float = 1e-8,
) -> Optional[float]:
    if len(gt_frames) == 0 or len(pred_frames) == 0:
        return None
    assert len(gt_frames) == len(pred_frames), (
        "GT/pred frame count mismatch for PSNR: "
        f"len(gt_frames)={len(gt_frames)} len(pred_frames)={len(pred_frames)}. "
        "This indicates temporal misalignment in future-video capture."
    )
    num_frames = len(gt_frames)

    frame_psnr_values = []
    for gt_frame, pred_frame in zip(gt_frames[:num_frames], pred_frames[:num_frames]):
        gt_image = _frame_to_rgb_array(gt_frame)
        pred_image = _frame_to_rgb_array(pred_frame)
        target_h, target_w = pred_image.shape[:2]
        if gt_image.shape[:2] != (target_h, target_w):
            gt_image = np.array(
                Image.fromarray(gt_image).resize((target_w, target_h), resample=Image.BILINEAR)
            )

        gt_f32 = gt_image.astype(np.float32)
        pred_f32 = pred_image.astype(np.float32)
        mse = float(np.mean((pred_f32 - gt_f32) ** 2))
        psnr = 10.0 * np.log10((255.0 * 255.0) / max(mse, eps))
        frame_psnr_values.append(float(psnr))

    if len(frame_psnr_values) == 0:
        return None
    return float(np.mean(frame_psnr_values))


def _predict_action_chunk(
    obs: dict,
    task_description: str,
    model: torch.nn.Module,
    processor: GeoAlignWAMProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    env=None,
) -> tuple[np.ndarray, dict, Optional[list[Image.Image]]]:
    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    if num_inference_steps_cfg is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))
    else:
        num_inference_steps = int(num_inference_steps_cfg)
    prompt_template = DEFAULT_PROMPT
    prompt = prompt_template.format(task=task_description)

    image, proprio, imgs = _obs_to_model_input(
        obs,
        cfg=cfg,
        processor=processor,
        width=input_w,
        height=input_h,
        device=model_device,
        dtype=model.torch_dtype,
        env=env,
    )

    infer_kwargs = {
        "prompt": prompt,
        "input_image": image,
        "action_horizon": action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": num_inference_steps,
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
    }
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    predicted_future_frames = None
    if visualize_future_video:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)
    elif "num_video_frames" in inspect.signature(model.infer_action).parameters:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)

    with torch.no_grad():
        if visualize_future_video:
            pred = model.infer_joint(**infer_kwargs)
            predicted_future_frames = _select_predicted_future_frames(pred["video"], cfg)
        else:
            pred = model.infer_action(**infer_kwargs)
    action = pred["action"]  # [T, D]

    action = _denormalize_action(action, processor)[0]  # [T, D]

    # The dataloader flips the sign of the gripper action to align with other datasets
    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
    action[..., -1] = action[..., -1] * 2 - 1
    if os.environ.get("GRIPPER_SKIP_INVERT", "0") != "1":
        action = invert_gripper_action(action)
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action[..., -1] = np.sign(action[..., -1])
    if os.environ.get("DUMP_ACTION") == "1":
        import numpy as _np
        print("[ACT] mean=%.3f std=%.3f min=%.3f max=%.3f t0=%s" % (float(_np.mean(action)), float(_np.std(action)), float(_np.min(action)), float(_np.max(action)), [round(float(x),3) for x in action[0]]), flush=True)
    return action, imgs, predicted_future_frames


def _get_max_steps(task_suite_name: str) -> int:
    suite_steps = {
        "libero_spatial": 400,
        "libero_object": 400,
        "libero_goal": 400,
        "libero_10": 700,
        "libero_90": 700,
        "libero_spatial_occluded": 400, "libero_object_occluded": 400, "libero_goal_occluded": 400, "libero_10_occluded": 700,
    }
    if task_suite_name not in suite_steps:
        raise ValueError(f"Unknown task suite: {task_suite_name}")
    return suite_steps[task_suite_name]


def run_single_episode(
    env,
    initial_state,
    task_description: str,
    model: torch.nn.Module,
    processor: GeoAlignWAMProcessor,
    cfg: DictConfig,
    episode_idx: int,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> tuple[bool, list, list[dict[str, Any]], Optional[float]]:
    max_steps = _get_max_steps(cfg.EVALUATION.task_suite_name)
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 5))
    use_action_ensembler = bool(cfg.EVALUATION.get("use_action_ensembler", False))
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    capture_steps = set(_get_future_frame_capture_steps(cfg)[1:])
    _is_4d = int(processor.num_output_cameras) >= 4
    if _is_4d:
        _img0 = processor.shape_meta["images"][0]["shape"]
        _h0, _w0 = int(_img0[1]), int(_img0[2])
        _pm_scale = float(os.environ.get("PM_INPUT_SCALE") or cfg.EVALUATION.get("pm_input_scale", 0.6))
        _skip_wrist_crop = (
            str(cfg.EVALUATION.get("task_suite_name", "")) == "libero_spatial"
            and bool(cfg.EVALUATION.get("skip_wrist_floor_crop", False))
        )

    env.reset()
    obs = env.set_init_state(initial_state)
    if use_action_ensembler:
        ensembler = ActionEnsembler()
        ensembler.reset()

    replay_images = []
    predicted_future_video_clips: list[dict[str, Any]] = []
    episode_future_clip_psnr: list[float] = []
    pending_actions: list[list[float]] = []
    current_predicted_future_clip: Optional[dict[str, Any]] = None
    current_replan_step = 0
    current_replan_idx = -1

    t = 0
    done = False
    pbar = tqdm(total=max_steps + num_steps_wait, desc=f"Episode {episode_idx + 1}")
    while t < max_steps + num_steps_wait:
        pbar.update(1)
        if t < num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            t += 1
            continue

        if len(pending_actions) == 0:
            action_chunk, imgs, predicted_future_frames = _predict_action_chunk(
                obs=obs,
                task_description=task_description,
                model=model,
                processor=processor,
                cfg=cfg,
                env=env,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
            )
            if predicted_future_frames is not None:
                current_replan_idx += 1
                current_predicted_future_clip = {
                    "replan_idx": current_replan_idx,
                    "gt_frames": [(_render_4d_image(env, _h0, _w0, _pm_scale, skip_wrist_floor_crop=_skip_wrist_crop) if _is_4d else imgs.copy())],
                    "pred_frames": predicted_future_frames,
                }
            else:
                current_predicted_future_clip = None
            current_replan_step = 0
            if use_action_ensembler:
                ensembler.add_actions(action_chunk, t)
                pending_actions = [ensembler.get_action(ts).tolist() for ts in range(t, t + replan_steps)]
            else:
                pending_actions = action_chunk[:replan_steps].tolist()
            replay_images.append(imgs.copy())
        else:
            imgs = get_libero_image(obs)
            replay_images.append(imgs.copy())

        obs, _, done, _ = env.step(pending_actions.pop(0))
        if visualize_future_video and current_predicted_future_clip is not None:
            current_replan_step += 1
            if current_replan_step in capture_steps:
                current_predicted_future_clip["gt_frames"].append(
                    _render_4d_image(env, _h0, _w0, _pm_scale, skip_wrist_floor_crop=_skip_wrist_crop) if _is_4d else get_libero_image(obs)
                )
            if done or len(pending_actions) == 0:
                expected_frame_count = 1 + sum(
                    1 for capture_step in capture_steps if capture_step <= current_replan_step
                )
                gt_len = len(current_predicted_future_clip["gt_frames"])
                pred_len = len(current_predicted_future_clip["pred_frames"])
                assert gt_len == expected_frame_count, (
                    "GT future frames do not match expected capture count: "
                    f"gt_len={gt_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']} "
                    f"current_replan_step={current_replan_step} capture_steps={sorted(capture_steps)}."
                )
                assert pred_len >= expected_frame_count, (
                    "Predicted future frames shorter than expected capture count: "
                    f"pred_len={pred_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                if pred_len != expected_frame_count:
                    logging.info(
                        "Align predicted clip length to executed steps: "
                        "episode=%s replan=%s done=%s expected=%s pred_full=%s",
                        episode_idx,
                        current_predicted_future_clip["replan_idx"],
                        done,
                        expected_frame_count,
                        pred_len,
                    )
                current_predicted_future_clip["pred_frames"] = current_predicted_future_clip["pred_frames"][
                    :expected_frame_count
                ]
                assert len(current_predicted_future_clip["gt_frames"]) == len(
                    current_predicted_future_clip["pred_frames"]
                ), (
                    "GT/pred frame count mismatch after alignment: "
                    f"len(gt_frames)={len(current_predicted_future_clip['gt_frames'])} "
                    f"len(pred_frames)={len(current_predicted_future_clip['pred_frames'])} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                clip_psnr = _compute_clip_mean_psnr(
                    current_predicted_future_clip["gt_frames"],
                    current_predicted_future_clip["pred_frames"],
                )
                if clip_psnr is not None:
                    episode_future_clip_psnr.append(clip_psnr)
                predicted_future_video_clips.append(current_predicted_future_clip)
                current_predicted_future_clip = None
        if done:
            break
        t += 1
    pbar.close()

    episode_mean_psnr = (
        float(np.mean(episode_future_clip_psnr)) if len(episode_future_clip_psnr) > 0 else None
    )
    return bool(done), replay_images, predicted_future_video_clips, episode_mean_psnr


def run_single_task(
    task,
    initial_states,
    model: torch.nn.Module,
    processor: GeoAlignWAMProcessor,
    cfg: DictConfig,
    video_dir: Path,
    predicted_video_dir: Path,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
) -> dict:
    _is_4d = int(processor.num_output_cameras) >= 4
    env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, cfg.get("seed"), camera_depths=_is_4d)
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    results = {
        "successes": 0,
        "failure_episodes": [],
        "success_episodes": [],
        "task_description": task_description,
    }
    if visualize_future_video:
        results["episode_future_video_psnr"] = []
        results["future_video_psnr_mean"] = None

    for trial_idx in range(int(cfg.EVALUATION.num_trials)):
        success, replay_images, predicted_future_video_clips, episode_mean_psnr = run_single_episode(
            env=env,
            initial_state=initial_states[trial_idx],
            task_description=task_description,
            model=model,
            processor=processor,
            cfg=cfg,
            episode_idx=trial_idx,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
        )
        if success:
            results["successes"] += 1
            results["success_episodes"].append(trial_idx)
        else:
            results["failure_episodes"].append(trial_idx)
        if visualize_future_video:
            results["episode_future_video_psnr"].append(episode_mean_psnr)

        save_rollout_video(
            video_dir,
            replay_images,
            f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
            success=success,
            task_description=task_description,
        )
        if visualize_future_video:
            if len(predicted_future_video_clips) == 0:
                logging.warning(
                    "No predicted future frames collected for task %s trial %s.",
                    cfg.EVALUATION.task_id,
                    trial_idx,
                )
            else:
                all_gt_frames = []
                all_pred_frames = []
                for clip in predicted_future_video_clips:
                    all_gt_frames.extend(clip["gt_frames"])
                    all_pred_frames.extend(clip["pred_frames"])
                    save_prediction_video(
                        predicted_video_dir,
                        clip["gt_frames"],
                        clip["pred_frames"],
                        f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                        clip["replan_idx"],
                        success=success,
                        task_description=task_description,
                    )
                save_prediction_video(
                    predicted_video_dir,
                    all_gt_frames,
                    all_pred_frames,
                    f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                    "all",
                    success=success,
                    task_description=task_description,
                )

    if visualize_future_video:
        valid_episode_psnr = [x for x in results["episode_future_video_psnr"] if x is not None]
        if len(valid_episode_psnr) > 0:
            results["future_video_psnr_mean"] = float(np.mean(valid_episode_psnr))
    return results


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def eval_single_process(cfg: DictConfig):
    start_time = time.time()
    partial_state = PartialState()
    partial_state.config = cfg

    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _validate_visualize_future_video_cfg(cfg)

    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num != 1:
        raise ValueError(
            "Only env_num=1 is supported in eval_libero_single.py. "
            "Use run_libero_manager/run_libero_parallel_test.sh for multi-GPU task parallelism."
        )

    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    _force_base_load_for_lora_ckpt(cfg)
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(model_device).eval()

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: GeoAlignWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    logging.info("Using dataset stats: %s", dataset_stats_path)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    if action_horizon_cfg is None:
        action_horizon = int(cfg.data.train.num_frames) - 1
    else:
        action_horizon = int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")

    video_size = cfg.data.train.get("video_size", [224, 224])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    input_h = int(video_size[0])
    input_w = int(video_size[1])
    concat_multi_camera = cfg.data.train.get("concat_multi_camera", None)
    shape_meta_images = [meta["shape"] for meta in processor.shape_meta["images"]]

    local_log_dir = Path(cfg.EVALUATION.output_dir)
    local_log_dir.mkdir(parents=True, exist_ok=True)
    video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    predicted_video_dir = local_log_dir / cfg.EVALUATION.task_suite_name / "predicted_videos"
    if bool(cfg.EVALUATION.get("visualize_future_video", False)):
        predicted_video_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.EVALUATION.task_suite_name]()
    task = task_suite.get_task(cfg.EVALUATION.task_id)
    initial_states = task_suite.get_task_init_states(cfg.EVALUATION.task_id)

    while len(initial_states) < int(cfg.EVALUATION.num_trials):
        initial_states.extend(initial_states[: (int(cfg.EVALUATION.num_trials) - len(initial_states))])

    results = {
        "task_suite": cfg.EVALUATION.task_suite_name,
        "task_id": cfg.EVALUATION.task_id,
        "task_description": None,
        "successes": 0,
        "total_episodes": int(cfg.EVALUATION.num_trials),
        "gpu_id": int(cfg.gpu_id),
        "success_episodes": [],
        "failure_episodes": [],
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": 0,
    }

    logging.info("Running LIBERO evaluation with env_num=1")
    task_results = run_single_task(
        task=task,
        initial_states=initial_states,
        model=model,
        processor=processor,
        cfg=cfg,
        video_dir=video_dir,
        predicted_video_dir=predicted_video_dir,
        action_horizon=action_horizon,
        input_w=input_w,
        input_h=input_h,
        model_device=model_device,
    )
    results.update(task_results)

    results["duration"] = time.time() - start_time
    output_dir = Path(cfg.EVALUATION.output_dir) / cfg.EVALUATION.task_suite_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"gpu{cfg.gpu_id}_task{cfg.EVALUATION.task_id}_results.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, cls=NumpyEncoder)

    print(
        f"Task {cfg.EVALUATION.task_id} completed: "
        f"{results['successes']}/{cfg.EVALUATION.num_trials} successes"
    )
    if results.get("future_video_psnr_mean") is not None:
        print(f"Task {cfg.EVALUATION.task_id} future-video PSNR mean: {results['future_video_psnr_mean']:.4f}")
    print(f"Time taken: {results['duration']:.2f} seconds")
    return results


if __name__ == "__main__":
    eval_single_process()
