"""Step 1 precheck for layout='all24' (24 tactile buttons + 8 physical knobs).

Verifies Section 18.5 Constraints 1 & 3 BEFORE any RL/vision training:
  1. Static zero-penetration check (0 initial contacts, 0 button displacement).
  2. Real photo UV alignment overlay (`figures/all24/panel_uv_all24_8knobs.png`).
  3. Third-person camera (`cam_bench_d435i`) projection & occlusion check (`figures/all24/bench_cam_all24_projection.png`).
  4. Corridor reachability & knob-clearance probe for all 24 buttons (`logs/all24/precheck_all24.json`).
  5. Backward-compatibility check verifying `layout='3btn'` stays intact (3 buttons, 3 knobs, 47-D obs).
"""

from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path

_SKLEARN_MSVCP = Path(r"D:\program\python3.12\Lib\site-packages\sklearn\.libs\msvcp140.dll")
if _SKLEARN_MSVCP.exists():
    ctypes.CDLL(str(_SKLEARN_MSVCP))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import y1_o6_model  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from oscilloscope_env import OscilloscopeEnv  # noqa: E402
from y1_o6_model import (  # noqa: E402
    ALL8_KNOB_SPECS,
    ALL24_BUTTON_SPECS,
    DEFAULT_CTRL,
    HARD_GAP_BUTTONS,
    HELD_OUT_BUTTONS,
    LAB_DIR,
    PANEL_TEX,
    SCOPE_H,
    SCOPE_W,
    SCOPE_Y_MAX,
    SCOPE_Z_MAX,
    build_y1_o6_model,
)

FIG_DIR = LAB_DIR / "figures" / "all24"
LOG_DIR = LAB_DIR / "logs" / "all24"


def _project_point_to_cam(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    p_world: np.ndarray,
    width: int = 128,
    height: int = 128,
) -> tuple[float, float, float]:
    """Project 3D world point to camera pixel (u, v) and depth z_cam (m)."""
    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)  # cols: right, up, -forward
    p_cam = cam_mat.T @ (p_world - cam_pos)
    z_depth = float(-p_cam[2])
    if z_depth <= 1e-6:
        return (-1.0, -1.0, z_depth)
    fovy = math.radians(float(model.cam_fovy[cam_id]))
    fy = (height * 0.5) / math.tan(fovy * 0.5)
    fx = fy
    u = width * 0.5 + fx * (float(p_cam[0]) / z_depth)
    v = height * 0.5 - fy * (float(p_cam[1]) / z_depth)
    return (float(u), float(v), z_depth)


def _check_geom_pairwise_overlaps() -> list[dict]:
    """Check true 2D Y-Z overlaps among all 24 box button caps and 8 circular knob cylinders."""
    overlaps = []
    # Button-Button (box vs box)
    for i in range(len(ALL24_BUTTON_SPECS)):
        k1, y1, z1, _ = ALL24_BUTTON_SPECS[i]
        for j in range(i + 1, len(ALL24_BUTTON_SPECS)):
            k2, y2, z2, _ = ALL24_BUTTON_SPECS[j]
            oy = 0.0116 - abs(y1 - y2)
            oz = 0.0084 - abs(z1 - z2)
            if oy > 0.0 and oz > 0.0:
                overlaps.append({"a": f"btn_{k1}", "b": f"btn_{k2}", "pen_mm": round(min(oy, oz) * 1000.0, 2)})
    # Button-Knob (box vs circle exact distance)
    for kb, yb, zb, _ in ALL24_BUTTON_SPECS:
        for kk, yk, zk, rad, _, _ in ALL8_KNOB_SPECS:
            dy = max(0.0, abs(yk - yb) - 0.0058)
            dz = max(0.0, abs(zk - zb) - 0.0042)
            dist = math.hypot(dy, dz)
            if dist < rad:
                overlaps.append({"a": f"btn_{kb}", "b": f"knob_{kk}", "pen_mm": round((rad - dist) * 1000.0, 2)})
    # Knob-Knob (circle vs circle)
    for i in range(len(ALL8_KNOB_SPECS)):
        k1, y1, z1, r1, _, _ = ALL8_KNOB_SPECS[i]
        for j in range(i + 1, len(ALL8_KNOB_SPECS)):
            k2, y2, z2, r2, _, _ = ALL8_KNOB_SPECS[j]
            d = math.hypot(y1 - y2, z1 - z2)
            if d < (r1 + r2):
                overlaps.append({"a": f"knob_{k1}", "b": f"knob_{k2}", "pen_mm": round((r1 + r2 - d) * 1000.0, 2)})
    return overlaps


def _render_uv_overlay(out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    im = np.asarray(Image.open(PANEL_TEX))
    h, w = im.shape[:2]
    fig, ax = plt.subplots(figsize=(13.0, 6.5), dpi=140)
    ax.imshow(im)

    for key, y, z, _ in ALL24_BUTTON_SPECS:
        u = (SCOPE_Y_MAX - y) / SCOPE_W
        v = (SCOPE_Z_MAX - z) / SCOPE_H
        hw_px = (0.0058 / SCOPE_W) * w
        hh_px = (0.0042 / SCOPE_H) * h
        cx, cy = u * w, v * h
        if key in HELD_OUT_BUTTONS:
            ec, lw = "#00e5ff", 2.4
        elif key in HARD_GAP_BUTTONS:
            ec, lw = "#f59e0b", 2.0
        else:
            ec, lw = "#22c55e", 1.8
        ax.add_patch(Rectangle((cx - hw_px, cy - hh_px), 2 * hw_px, 2 * hh_px, fill=False, ec=ec, lw=lw))
        ax.plot(cx, cy, "o", ms=2.5, color=ec)
        ax.text(cx, cy - hh_px - 3, key, fontsize=6.5, color="white", ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.12", fc="black", alpha=0.65, ec="none"))

    for key, y, z, rad, _, _ in ALL8_KNOB_SPECS:
        u = (SCOPE_Y_MAX - y) / SCOPE_W
        v = (SCOPE_Z_MAX - z) / SCOPE_H
        r_px = (rad / SCOPE_W) * w
        cx, cy = u * w, v * h
        ax.add_patch(Circle((cx, cy), r_px, fill=False, ec="#ef4444", lw=2.0, ls="--"))
        ax.text(cx, cy, key, fontsize=6.0, color="#fecaca", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.1", fc="#7f1d1d", alpha=0.72, ec="none"))

    ax.set_xlim(w * 0.50, w)
    ax.set_ylim(h * 0.90, h * 0.08)
    ax.set_title(
        "SDS 1102A 全盘 24 键 + 8 旋钮 UV 对齐核验（绿=常规训练键 | 橙=窄缝难键 | 青=4颗未见留出键 | 红虚圆=8旋钮障碍）",
        fontsize=11, fontweight="bold",
    )
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _check_static_and_3btn() -> dict:
    m3 = build_y1_o6_model(layout="3btn")
    e3 = OscilloscopeEnv(task="press", target="all", layout="3btn", domain_rand=False)
    o3, _ = e3.reset(seed=0)
    e3.close()
    compat_3btn = (len(e3.all_buttons) == 3) and (len(e3.all_knobs) == 3) and (o3.shape == (47,))

    m24 = build_y1_o6_model(layout="all24")
    d24 = mujoco.MjData(m24)
    d24.qpos[:] = 0.0
    d24.ctrl[:] = DEFAULT_CTRL
    # Set robot joints to DEFAULT_CTRL home
    for i in range(6):
        jid = mujoco.mj_name2id(m24, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i+1}")
        d24.qpos[m24.jnt_qposadr[jid]] = DEFAULT_CTRL[i]
    for _ in range(50):
        mujoco.mj_step(m24, d24)
    max_btn_disp = 0.0
    for k, *_ in ALL24_BUTTON_SPECS:
        jid = mujoco.mj_name2id(m24, mujoco.mjtObj.mjOBJ_JOINT, f"j_btn_{k}")
        max_btn_disp = max(max_btn_disp, abs(float(d24.qpos[m24.jnt_qposadr[jid]])))
    overlaps = _check_geom_pairwise_overlaps()
    return {
        "compat_3btn_ok": bool(compat_3btn),
        "static_ncon_all24": int(d24.ncon),
        "static_max_btn_disp_mm": round(max_btn_disp * 1000.0, 4),
        "pairwise_yz_overlaps": overlaps,
        "num_buttons_all24": len(ALL24_BUTTON_SPECS),
        "num_knobs_all24": len(ALL8_KNOB_SPECS),
    }


def _probe_reach_and_occlusion(out_cam_png: Path) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = OscilloscopeEnv(task="press", target="ch1", layout="all24", domain_rand=False, max_steps=180)
    cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_bench_d435i")
    rgb_r = mujoco.Renderer(env.model, height=128, width=128)
    dep_r = mujoco.Renderer(env.model, height=128, width=128)
    dep_r.enable_depth_rendering()

    # Home camera render for overlay
    env.reset(seed=0)
    mujoco.mj_forward(env.model, env.data)
    rgb_r.update_scene(env.data, camera="cam_bench_d435i")
    home_rgb = rgb_r.render().copy()
    dep_r.update_scene(env.data, camera="cam_bench_d435i")
    home_dep = dep_r.render().copy()

    rows = []
    for key, *_ in ALL24_BUTTON_SPECS:
        env.target_spec = key
        obs, _ = env.reset(seed=0)
        mujoco.mj_forward(env.model, env.data)
        p_tgt = env.data.site_xpos[env._btn_sids[key]].copy()
        u, v, z_true = _project_point_to_cam(env.model, env.data, cam_id, p_tgt, 128, 128)
        in_view = (2 <= u <= 125) and (2 <= v <= 125)
        home_occ = False
        dep_diff_mm = 0.0
        if in_view:
            z_ren = float(home_dep[int(round(v)), int(round(u))])
            dep_diff_mm = (z_true - z_ren) * 1000.0
            home_occ = dep_diff_mm > 25.0

        # True reachability probe: align Y,Z strictly at safe X = 0.300, then push gently along +X to depth >= 2.5 mm
        min_dist_mm = 999.0
        max_depth_mm = 0.0
        max_obs_f = 0.0
        reached = False
        wrong_hit = False
        phase = 0
        for _ in range(170):
            p_idx = env.data.site_xpos[env._sid_idx]
            yz_err = float(np.linalg.norm(p_idx[1:] - p_tgt[1:]))
            if phase == 0:
                wp = np.array([0.300, p_idx[1], p_idx[2]], dtype=np.float64)
                if p_idx[0] <= 0.308:
                    phase = 1
            elif phase == 1:
                wp = np.array([0.300, p_tgt[1], p_tgt[2]], dtype=np.float64)
                if yz_err < 0.0020:
                    phase = 2
            else:
                wp = np.array([p_tgt[0] + 0.010, p_tgt[1], p_tgt[2]], dtype=np.float64)
            a = np.zeros(12, dtype=np.float64)
            if phase == 2:
                a[0] = float(np.clip((wp[0] - p_idx[0]) / 0.012, -0.25, 0.25))
                a[1:3] = np.clip((wp[1:3] - p_idx[1:3]) / 0.006, -0.5, 0.5)
            else:
                a[:3] = np.clip((wp - p_idx) / 0.015, -0.45, 0.45)
            obs, _, term, trunc, info = env.step(a)
            min_dist_mm = min(min_dist_mm, float(info["dist_mm"]))
            max_depth_mm = max(max_depth_mm, float(info["depth_mm"]))
            max_obs_f = max(max_obs_f, float(info["max_obs_force_N"]))
            wrong_hit = wrong_hit or bool(info["wrong_btn"])
            if info["is_success"]:
                reached = True
                break
            if term or trunc:
                break

        rows.append({
            "button": key,
            "held_out": key in HELD_OUT_BUTTONS,
            "hard_gap": key in HARD_GAP_BUTTONS,
            "u_128": round(u, 1),
            "v_128": round(v, 1),
            "in_view": bool(in_view),
            "home_occluded": bool(home_occ),
            "dep_diff_mm": round(dep_diff_mm, 1),
            "corridor_reached": bool(reached),
            "max_depth_mm": round(max_depth_mm, 2),
            "min_dist_mm": round(min_dist_mm, 2),
            "max_obs_force_N": round(max_obs_f, 2),
            "wrong_hit": bool(wrong_hit),
        })

    # Plot 128x128 bench camera projection check
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=150)
    ax.imshow(home_rgb)
    for r in rows:
        col = "#00e5ff" if r["held_out"] else ("#ef4444" if (not r["in_view"] or r["home_occluded"]) else "#22c55e")
        if 0 <= r["u_128"] <= 127 and 0 <= r["v_128"] <= 127:
            ax.plot(r["u_128"], r["v_128"], "o", ms=5, color=col, mec="black", mew=0.6)
            ax.text(r["u_128"], r["v_128"] - 2.2, r["button"], fontsize=5.2, color="white", ha="center",
                    bbox=dict(boxstyle="round,pad=0.08", fc="black", alpha=0.55, ec="none"))
    ax.set_title("cam_bench_d435i (128x128) 全盘 24 键投影与遮挡检测", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_cam_png)
    plt.close(fig)

    rgb_r.close()
    dep_r.close()
    env.close()
    return rows


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    static = _check_static_and_3btn()
    print("=== STATIC & COMPAT CHECK ===")
    print(json.dumps(static, indent=2, ensure_ascii=False))
    uv_png = FIG_DIR / "panel_uv_all24_8knobs.png"
    cam_png = FIG_DIR / "bench_cam_all24_projection.png"
    _render_uv_overlay(uv_png)
    rows = _probe_reach_and_occlusion(cam_png)
    summary = {
        "static": static,
        "held_out_buttons": list(HELD_OUT_BUTTONS),
        "hard_gap_buttons": list(HARD_GAP_BUTTONS),
        "n_in_view": sum(1 for r in rows if r["in_view"]),
        "n_home_occluded": sum(1 for r in rows if r["home_occluded"]),
        "n_corridor_reached": sum(1 for r in rows if r["corridor_reached"]),
        "buttons": rows,
    }
    out_json = LOG_DIR / "precheck_all24.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ALL 24 BUTTONS PRECHECK ===")
    for r in rows:
        tag = "[HELD]" if r["held_out"] else ("[HARD]" if r["hard_gap"] else "      ")
        print(
            f"{tag} {r['button']:12s} uv=({r['u_128']:5.1f},{r['v_128']:5.1f}) "
            f"in={int(r['in_view'])} occ={int(r['home_occluded'])} "
            f"reach={int(r['corridor_reached'])} dep={r['max_depth_mm']:4.2f}mm "
            f"minD={r['min_dist_mm']:5.2f}mm obsF={r['max_obs_force_N']:5.2f}N wrong={int(r['wrong_hit'])}"
        )
    print(f"\nSUMMARY: in_view={summary['n_in_view']}/24 home_occ={summary['n_home_occluded']}/24 corridor_reached={summary['n_corridor_reached']}/24")
    print(f"Saved: {uv_png}, {cam_png}, {out_json}")


if __name__ == "__main__":
    main()
