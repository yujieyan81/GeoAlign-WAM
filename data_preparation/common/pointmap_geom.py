"""Shared LIBERO pointmap geometry — single source of truth for BOTH
phase0_libero.py (offline data gen) and eval (online obs construction).

Extracted VERBATIM from phase0_libero.py (2026-06-10); behavior byte-identical
(verified by re-running phase0 on 2 demos vs .bak_pre_geom). Reusing this in eval
guarantees the eval pointmap is normalized with the EXACT same geometry pipeline
as the training data (only the iso `scale` differs: phase0 = per-episode global,
eval = fixed ~0.6 since no future episode online).

Primitives (compose differently in phase0 vs eval):
  Tbw, render_cam, z_table_base, apply_dist_cap, apply_floor_crop, iso_u8
"""
import os
import numpy as np
import cv2
from robosuite.utils import camera_utils as cu

DEPTH_LO_DEFAULT, DEPTH_HI_DEFAULT = 0.02, 5.0

# --- CAM_ZOOM_BACK experiment switch -----------------------------------------
# When env var CAM_ZOOM_BACK is set (meters, non-empty), the agentview camera is
# moved N meters BACKWARD along its viewing axis (zoom out: scene appears smaller,
# wider FOV coverage) before each render. Only agentview is affected; wrist
# (robot0_eye_in_hand) and all other cameras are untouched. Unset => no-op,
# byte-identical to prior behavior. Used to test closed-loop success-rate
# sensitivity to a shifted (out-of-distribution) viewpoint.
_CAM_ZOOM_ORIG_POS = {}  # cid -> original cam_pos (np.ndarray copy), cached once for idempotency


def _apply_cam_zoom_back(env, cam):
    """If CAM_ZOOM_BACK set and cam=='agentview', set agentview cam_pos to
    (original + back_dir * N) and forward() the sim. Idempotent: original cam_pos
    is cached per camera-id on first call and every call recomputes from that
    cached original, so repeated renders keep the camera stable at original+N
    (no cumulative drift)."""
    if cam != "agentview":
        return
    val = os.environ.get("CAM_ZOOM_BACK", "")
    if val == "":
        return
    n = float(val)
    cid = env.sim.model.camera_name2id("agentview")
    if cid not in _CAM_ZOOM_ORIG_POS:
        _CAM_ZOOM_ORIG_POS[cid] = np.array(env.sim.model.cam_pos[cid], dtype=np.float64).copy()
    orig = _CAM_ZOOM_ORIG_POS[cid]
    # mujoco camera looks along its local -Z; cam_mat0 (3x3, row-major) cols are the
    # camera's local axes in world frame -> col 2 = local +Z in world = "back" dir.
    back_dir = np.array(env.sim.model.cam_mat0[cid], dtype=np.float64).reshape(3, 3)[:, 2]
    env.sim.model.cam_pos[cid] = orig + back_dir * n
    env.sim.forward()



# --- CAM angle (azimuth/elevation orbit) experiment switch --------------------
# CAM_YAW_DEG / CAM_PITCH_DEG (degrees): orbit the agentview camera around its
# table-target pivot (look ray ∩ plane z=CAM_PIVOT_Z, default 0.85), keeping it
# aimed at the pivot. Tests closed-loop sensitivity to a rotated viewpoint
# (distinct from CAM_ZOOM_BACK which only translates along the view axis).
_CAM_ANGLE_ORIG = {}  # cid -> (orig_pos, orig_mat0) cached once for idempotency


def _mat2quat(R):
    """3x3 world rotation -> mujoco quat [w,x,y,z], normalized."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s; x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def _apply_cam_angle(env, cam, yaw=None, pitch=None):
    """Orbit agentview by yaw (about world Z) / pitch (about cam right axis) around
    the table-target pivot, aim preserved. Idempotent via cached pristine (pos, mat0).
    Only agentview; other cams => no-op.

    Two modes:
      - env mode (yaw=pitch=None, DEFAULT): read CAM_YAW_DEG/CAM_PITCH_DEG; (0,0) => no-op.
        Byte-identical to prior single-view behavior (used by eval viewpoint experiments).
      - explicit mode (yaw/pitch given, multi-view orbit data-gen): use the given angles;
        (0,0) RESTORES the pristine pose (R=identity) instead of no-op, so view yaw=0 = original.
    """
    if cam != "agentview":
        return
    if yaw is None and pitch is None:
        yaw = float(os.environ.get("CAM_YAW_DEG", "") or 0.0)
        pitch = float(os.environ.get("CAM_PITCH_DEG", "") or 0.0)
        if yaw == 0.0 and pitch == 0.0:
            return
    else:
        yaw = float(yaw or 0.0); pitch = float(pitch or 0.0)
    cid = env.sim.model.camera_name2id("agentview")
    if cid not in _CAM_ANGLE_ORIG:
        _CAM_ANGLE_ORIG[cid] = (
            np.array(env.sim.model.cam_pos[cid], dtype=np.float64).copy(),
            np.array(env.sim.model.cam_mat0[cid], dtype=np.float64).reshape(3, 3).copy(),
        )
    orig_pos, Rc = _CAM_ANGLE_ORIG[cid]
    look = -Rc[:, 2]
    pivz = float(os.environ.get("CAM_PIVOT_Z", "0.85"))
    if abs(look[2]) < 1e-6:
        return
    pivot = orig_pos + look * ((pivz - orig_pos[2]) / look[2])
    cy, sy = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    R = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    if pitch != 0.0:
        ax = Rc[:, 0] / (np.linalg.norm(Rc[:, 0]) + 1e-12)
        cp, sp = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = (np.eye(3) + sp * K + (1 - cp) * (K @ K)) @ R
    env.sim.model.cam_pos[cid] = pivot + R @ (orig_pos - pivot)
    env.sim.model.cam_quat[cid] = _mat2quat(R @ Rc)
    env.sim.forward()


def Tbw(env, base_body="robot0_base"):
    """world->robot-base 4x4 transform (inverse of base body pose)."""
    bid = env.sim.model.body_name2id(base_body)
    T = np.eye(4)
    T[:3, :3] = env.sim.data.body_xmat[bid].reshape(3, 3)
    T[:3, 3] = env.sim.data.body_xpos[bid]
    return np.linalg.inv(T)


def render_cam(env, cam, nat, outh, outw,
               depth_lo=DEPTH_LO_DEFAULT, depth_hi=DEPTH_HI_DEFAULT, base_body="robot0_base"):
    """Render one camera -> (rgb_r u8 [outh,outw,3], pm_r f32 [outh,outw,3] robot-base XYZ, NaN=invalid).
    Same convention as phase0: flipud rgb+depth, GT-depth unproject, INTER_AREA rgb / INTER_NEAREST pm."""
    _apply_cam_zoom_back(env, cam)  # no-op unless CAM_ZOOM_BACK set and cam=="agentview"
    rep = env.sim.render(camera_name=cam, width=nat, height=nat, depth=True)
    rgb = np.flipud(rep[0]).astype(np.uint8)
    dep = cu.get_real_depth_map(env.sim, np.flipud(rep[1])[..., None])[..., 0]
    p2w = np.linalg.inv(cu.get_camera_transform_matrix(env.sim, cam, nat, nat))
    r, cc = np.mgrid[0:nat, 0:nat]
    z = dep
    cp = np.stack([cc * z, r * z, z, np.ones_like(z)], -1).reshape(-1, 4) @ p2w.T
    world = cp[:, :3] / cp[:, 3:4]
    base = (np.concatenate([world, np.ones((world.shape[0], 1))], -1) @ Tbw(env, base_body).T)[:, :3].reshape(nat, nat, 3)
    inv = (dep <= depth_lo) | (dep >= depth_hi)
    base[inv] = np.nan
    rgb_r = cv2.resize(rgb, (outw, outh), interpolation=cv2.INTER_AREA)
    pm_r = cv2.resize(base.astype(np.float32), (outw, outh), interpolation=cv2.INTER_NEAREST)
    if os.environ.get("GEOM_CANONICAL", "0") == "1":  # flipud(default)+fliplr = get_libero_image canonical; XYZ unchanged
        rgb_r = np.ascontiguousarray(rgb_r[:, ::-1])
        pm_r = np.ascontiguousarray(pm_r[:, ::-1])
    return rgb_r, pm_r


def z_table_base(env, base_body="robot0_base", floor_crop=True):
    """Table-top height in base frame via env.workspace_offset; None if floor arena / unavailable / disabled."""
    if not floor_crop:
        return None
    # FIX: eval 的 env 是 OffScreenRenderEnv wrapper, workspace_offset/_arena_type 在内层 env.env;
    # 解包到持有 workspace_offset 的那层(裸 env 立即命中 -> 行为不变, phase0 不受影响)
    _inner = env
    for _ in range(6):
        if hasattr(_inner, "workspace_offset") or getattr(_inner, "_arena_type", None) is not None:
            break
        _nxt = getattr(_inner, "env", None)
        if _nxt is None or _nxt is _inner:
            break
        _inner = _nxt
    env = _inner
    if getattr(env, "_arena_type", None) == "floor":
        return None  # EmptyArena (no table) -> cropping below table would destroy real geometry
    try:
        wo = np.asarray(env.workspace_offset, dtype=np.float64)
        return float((Tbw(env, base_body) @ np.array([wo[0], wo[1], wo[2], 1.0]))[2])
    except Exception:
        return None


def apply_dist_cap(pm, cap):
    """NaN out points farther than `cap` (base-frame dist); NaN treated as far. In-place + returns pm."""
    if cap and cap > 0:
        dist = np.linalg.norm(np.nan_to_num(pm, nan=1e9), axis=-1)
        pm[dist > cap] = np.nan
    return pm


def apply_floor_crop(pm, z_table, margin):
    """NaN out valid points with Z < z_table - margin. In-place. Returns (n_cropped, n_valid_before)."""
    if z_table is None:
        return 0, 0
    valid = np.isfinite(pm).all(-1)
    m = valid & (pm[..., 2] < z_table - margin)
    n_crop, n_valid = int(m.sum()), int(valid.sum())
    pm[m] = np.nan
    return n_crop, n_valid


def iso_u8(pm, center, scale):
    """Isotropic normalize -> u8: iso=(pm-center)/scale, NaN->0, clip[-1,1], ->u8. Matches phase0."""
    iso = (pm - center) / scale
    iso = np.where(np.isfinite(iso), iso, 0.0)
    iso = np.clip(iso, -1.0, 1.0)
    return ((iso + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def project_visible_agentview(env, rgb_src, pm_src, yaw, pitch, h0, w0, base_body="robot0_base"):
    """Reproject the agentview's VISIBLE point cloud (rgb_src + base-frame pm_src) onto a new
    agentview pose orbited by (yaw, pitch). Returns (holey rgb u8 [h0,w0,3], holey pm f32 [h0,w0,3]
    base-frame XYZ, NaN=hole). Empty pixels -> gray 127 (rgb) / NaN (pm). Depth-sorted z-buffer
    (nearest point wins). SINGLE SOURCE OF TRUTH for holey reprojection geometry — shared by eval
    (_render_5view_holey_image / _render_topdown_holey_image) and phase1 data gen, so the holey
    first-frame distribution is byte-consistent between train and eval (the only hard constraint).

    Extracted VERBATIM from eval_libero_single._project_visible_agentview_to_yaw (2026-06-29),
    only generalization: pitch is an explicit arg instead of read from PM_ORBIT_PITCH env.
    """
    valid = np.isfinite(pm_src).all(-1)
    if not valid.any():
        return np.full_like(rgb_src, 127), np.full_like(pm_src, np.nan, dtype=np.float32)

    _apply_cam_angle(env, "agentview", yaw=float(yaw), pitch=float(pitch))
    base_pts = pm_src[valid].astype(np.float64)
    colors = rgb_src[valid]
    T_base_to_world = np.linalg.inv(Tbw(env, base_body))
    world_h = np.concatenate([base_pts, np.ones((base_pts.shape[0], 1), dtype=np.float64)], axis=1) @ T_base_to_world.T
    world_to_pix = cu.get_camera_transform_matrix(env.sim, "agentview", int(w0), int(h0))
    pix = world_h @ world_to_pix.T
    z = pix[:, 2]
    good = np.isfinite(z) & (z > 1e-6)
    u = np.rint(pix[:, 0] / np.maximum(z, 1e-6)).astype(np.int64)
    v = np.rint(pix[:, 1] / np.maximum(z, 1e-6)).astype(np.int64)
    good &= (u >= 0) & (u < int(w0)) & (v >= 0) & (v < int(h0))

    rgb = np.full_like(rgb_src, 127)
    pm = np.full_like(pm_src, np.nan, dtype=np.float32)
    if not good.any():
        return rgb, pm

    flat = v[good] * int(w0) + u[good]
    depth = z[good]
    order = np.argsort(depth, kind="mergesort")
    flat_sorted = flat[order]
    _, first = np.unique(flat_sorted, return_index=True)
    sel_good = np.nonzero(good)[0][order[first]]
    vv = v[sel_good]
    uu = u[sel_good]
    rgb[vv, uu] = colors[sel_good]
    pm[vv, uu] = pm_src[valid][sel_good].astype(np.float32)
    return rgb, pm


# ===== birdview top-down (overhead "remote-sensing" map), cropped to the table =====
# SINGLE SOURCE OF TRUTH shared by phase0 GT (frames 1+), phase1 holey first-frame, and online eval.
# All three call render_birdview_topdown / holey_birdview_topdown -> byte-identical geometry, so the
# holey frame-0 and the GT frames 1+ are pixel-aligned (the hard constraint). The crop bbox is a FIXED
# constant (the birdview camera + table are fixed across all libero_spatial tasks -> arm-independent).
_BV_CAM = "birdview"
_BV_NAT = 256                                  # birdview render resolution the bbox was measured at
BIRDVIEW_TABLE_BBOX = (37, 46, 218, 233)       # (x0,y0,x1,y1) in _BV_NAT space; libero_spatial table


def _bv_crop_rgb(img, outh, outw):
    x0, y0, x1, y1 = BIRDVIEW_TABLE_BBOX
    return cv2.resize(img[y0:y1, x0:x1], (outw, outh), interpolation=cv2.INTER_AREA)


def _bv_crop_pm(pm, outh, outw):
    x0, y0, x1, y1 = BIRDVIEW_TABLE_BBOX
    return cv2.resize(pm[y0:y1, x0:x1], (outw, outh), interpolation=cv2.INTER_NEAREST)


def _birdview_base_pm(env, base_body):
    """Render the fixed birdview overhead camera -> (rgb_r u8 [_BV_NAT,_BV_NAT,3], pm base-frame XYZ,
    NaN=invalid). Same flipud + GT-depth unproject convention as render_cam."""
    rep = env.sim.render(camera_name=_BV_CAM, width=_BV_NAT, height=_BV_NAT, depth=True)
    rgb = np.flipud(rep[0]).astype(np.uint8)
    dep = cu.get_real_depth_map(env.sim, np.flipud(rep[1])[..., None])[..., 0]
    p2w = np.linalg.inv(cu.get_camera_transform_matrix(env.sim, _BV_CAM, _BV_NAT, _BV_NAT))
    r, cc = np.mgrid[0:_BV_NAT, 0:_BV_NAT]
    z = dep
    cp = np.stack([cc * z, r * z, z, np.ones_like(z)], -1).reshape(-1, 4) @ p2w.T
    world = cp[:, :3] / cp[:, 3:4]
    base = (np.concatenate([world, np.ones((world.shape[0], 1))], -1) @ Tbw(env, base_body).T)[:, :3].reshape(_BV_NAT, _BV_NAT, 3)
    inv = (dep <= DEPTH_LO_DEFAULT) | (dep >= DEPTH_HI_DEFAULT)
    base[inv] = np.nan
    return rgb, base.astype(np.float32)


def render_birdview_topdown(env, outh, outw, base_body="robot0_base",
                            dist_cap=2.0, floor_crop=True, z_floor_margin=0.05):
    """Real overhead birdview render cropped to the fixed table bbox -> (rgb u8, pm base-frame XYZ),
    both resized to (outh,outw). Used for phase0 GT (all frames) of the topdown stripe. PM gets the
    same dist-cap + floor-crop as the agentview source so holey and GT PM share processing."""
    rgb, pm = _birdview_base_pm(env, base_body)
    apply_dist_cap(pm, dist_cap)
    if floor_crop:
        zt = z_table_base(env, base_body, True)
        if zt is not None:
            apply_floor_crop(pm, zt, z_floor_margin)
    return _bv_crop_rgb(rgb, outh, outw), _bv_crop_pm(pm, outh, outw)


def holey_birdview_topdown(env, rgb_src, pm_src, outh, outw, base_body="robot0_base"):
    """Holey first-frame for the topdown stripe: reproject the agentview-visible point cloud
    (rgb_src + base-frame pm_src) onto the fixed birdview camera, gray-127 fill, depth-sorted z-buffer
    (nearest-to-birdview wins == object tops, matching the real birdview), then crop to the SAME fixed
    table bbox + resize. Returns (rgb u8 holey, pm base-frame XYZ NaN=hole), resized to (outh,outw).
    Identical geometry to render_birdview_topdown's crop -> frame-0 holey aligns with frames 1+ GT."""
    rgb = np.full((_BV_NAT, _BV_NAT, 3), 127, dtype=np.uint8)
    pm = np.full((_BV_NAT, _BV_NAT, 3), np.nan, dtype=np.float32)
    valid = np.isfinite(pm_src).all(-1)
    if valid.any():
        base_pts = pm_src[valid].astype(np.float64)
        colors = rgb_src[valid]
        T_base_to_world = np.linalg.inv(Tbw(env, base_body))
        world_h = np.concatenate([base_pts, np.ones((base_pts.shape[0], 1), dtype=np.float64)], axis=1) @ T_base_to_world.T
        world_to_pix = cu.get_camera_transform_matrix(env.sim, _BV_CAM, _BV_NAT, _BV_NAT)
        pix = world_h @ world_to_pix.T
        z = pix[:, 2]
        good = np.isfinite(z) & (z > 1e-6)
        u = np.rint(pix[:, 0] / np.maximum(z, 1e-6)).astype(np.int64)
        v = np.rint(pix[:, 1] / np.maximum(z, 1e-6)).astype(np.int64)
        good &= (u >= 0) & (u < _BV_NAT) & (v >= 0) & (v < _BV_NAT)
        if good.any():
            flat = v[good] * _BV_NAT + u[good]
            order = np.argsort(z[good], kind="mergesort")        # nearest to birdview first
            _, first = np.unique(flat[order], return_index=True)
            sel = np.nonzero(good)[0][order[first]]
            rgb[v[sel], u[sel]] = colors[sel]
            pm[v[sel], u[sel]] = pm_src[valid][sel].astype(np.float32)
    return _bv_crop_rgb(rgb, outh, outw), _bv_crop_pm(pm, outh, outw)
