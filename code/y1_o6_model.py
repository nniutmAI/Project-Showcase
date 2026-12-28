"""Y1 6-axis arm + Ø57 mm adapter + LinkerHand O6 Right + 1:1 SIGLENT SDS 1102A scene.

Geometry calibrated to the user's real hardware measurements:
  - Y1 base center -> oscilloscope front panel: X = 0.380 m
  - Y1 base plane -> CH1 button center:         Z = 0.110 m
  - Front panel texture cropped from user's real SIGLENT SDS 1102A photo
"""

from __future__ import annotations

import argparse
import ctypes
import math
import re
from pathlib import Path

_SKLEARN_MSVCP = Path(r"D:\program\python3.12\Lib\site-packages\sklearn\.libs\msvcp140.dll")
if _SKLEARN_MSVCP.exists():
    ctypes.CDLL(str(_SKLEARN_MSVCP))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = Path(__file__).resolve().parent
Y1_XML = PROJECT_ROOT / "robot_sdk/repos/y1_sdk_ros1_noetic/src/y1_description/mujoco_model/y1_no_gripper_description.xml"
O6_URDF = PROJECT_ROOT / "robot_sdk/repos/linkerhand-urdf/O6/right/linkerhand_o6_right.urdf"
ADAPTER_MODELS = PROJECT_ROOT / "cad/y1_o6_adapter/models"
PANEL_TEX = LAB_DIR / "assets/sds1102a_panel.png"

Y1_LINK6_FACE_X = 0.019
ADAPTER_STACK_H = 0.046
O6_BOSS_H = 0.002

# Real SIGLENT SDS 1102A dimensions (m), anchored at X_front=0.380, riser +14.5 cm (CH1 Z=0.255 m)
SCOPE_X_FRONT = 0.380
SCOPE_RISER_DZ = 0.145
SCOPE_W = 0.323
SCOPE_H = 0.157
SCOPE_D = 0.136
SCOPE_Y_MAX = -0.005 + 0.665 * SCOPE_W  # +0.2098 m (left edge of panel facing Y1)
SCOPE_Y_MIN = SCOPE_Y_MAX - SCOPE_W     # -0.1132 m
SCOPE_Z_MAX = 0.110 + SCOPE_RISER_DZ + 0.595 * SCOPE_H   # +0.3484 m (top edge of panel)
SCOPE_Z_MIN = SCOPE_Z_MAX - SCOPE_H     # +0.1914 m (bottom edge resting on desk riser)


def _cam_xyaxes(pos: list[float], target: list[float]) -> list[float]:
    fwd = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    return [*right.tolist(), *up.tolist()]


def _uv_to_yz(u: float, v: float) -> tuple[float, float]:
    return (SCOPE_Y_MAX - u * SCOPE_W, SCOPE_Z_MAX - v * SCOPE_H)


def _set_jparam(joint, attr: str, val: float) -> None:
    """Set MuJoCo MjsJoint scalar or 3-element polynomial array param compatibly across MuJoCo versions."""
    cur = getattr(joint, attr)
    if isinstance(cur, np.ndarray):
        arr = np.zeros_like(cur, dtype=float)
        arr[0] = float(val)
        setattr(joint, attr, arr)
    else:
        setattr(joint, attr, float(val))


ACTIVE_O6_JOINTS = (
    ("o6_rh_thumb_cmc_yaw", 0.0, 1.36),
    ("o6_rh_thumb_cmc_pitch", 0.0, 0.58),
    ("o6_rh_index_mcp_pitch", 0.0, 1.60),
    ("o6_rh_middle_mcp_pitch", 0.0, 1.60),
    ("o6_rh_ring_mcp_pitch", 0.0, 1.60),
    ("o6_rh_pinky_mcp_pitch", 0.0, 1.60),
)
MIMIC_O6_JOINTS = (
    ("o6_rh_thumb_ip", "o6_rh_thumb_cmc_pitch", 1.86),
    ("o6_rh_index_dip", "o6_rh_index_mcp_pitch", 0.89),
    ("o6_rh_middle_dip", "o6_rh_middle_mcp_pitch", 0.89),
    ("o6_rh_ring_dip", "o6_rh_ring_mcp_pitch", 0.89),
    ("o6_rh_pinky_dip", "o6_rh_pinky_mcp_pitch", 0.89),
)

# Physical spring buttons mapped straight onto photo UV locations
BUTTON_SPECS = (
    ("ch1", *_uv_to_yz(0.665, 0.595), [0.96, 0.84, 0.22, 0.92]),
    ("default", *_uv_to_yz(0.900, 0.195), [0.46, 0.68, 0.98, 0.92]),
    ("auto", *_uv_to_yz(0.940, 0.388), [0.24, 0.52, 0.98, 0.92]),
)
# Physical rotatable knobs mapped straight onto photo UV locations (legacy 3-knob layout)
KNOB_SPECS = (
    ("volts", *_uv_to_yz(0.665, 0.455), 0.011, 0.009, [0.96, 0.84, 0.20, 1.0]),
    ("sec", *_uv_to_yz(0.858, 0.455), 0.011, 0.009, [0.75, 0.78, 0.82, 1.0]),
    ("pos", *_uv_to_yz(0.665, 0.720), 0.007, 0.007, [0.96, 0.84, 0.20, 1.0]),
)

# Full SDS 1102A panel layout (layout="all24"): 24 tactile buttons + all 8 physical knobs
ALL24_BUTTON_SPECS = (
    # Left screen-side soft keys (5) - shifted down slightly to match grey caps cleanly
    ("soft1", *_uv_to_yz(0.594, 0.362), [0.88, 0.89, 0.90, 0.92]),
    ("soft2", *_uv_to_yz(0.591, 0.448), [0.88, 0.89, 0.90, 0.92]),
    ("soft3", *_uv_to_yz(0.588, 0.534), [0.88, 0.89, 0.90, 0.92]),
    ("soft4", *_uv_to_yz(0.585, 0.620), [0.88, 0.89, 0.90, 0.92]),
    ("soft5", *_uv_to_yz(0.582, 0.706), [0.88, 0.89, 0.90, 0.92]),
    # Top Menu 2x3 cluster (6)
    ("cursors", *_uv_to_yz(0.735, 0.200), [0.84, 0.85, 0.87, 0.92]),
    ("acquire", *_uv_to_yz(0.782, 0.200), [0.84, 0.85, 0.87, 0.92]),
    ("save_recall", *_uv_to_yz(0.830, 0.200), [0.84, 0.85, 0.87, 0.92]),
    ("measure", *_uv_to_yz(0.731, 0.305), [0.84, 0.85, 0.87, 0.92]),
    ("display", *_uv_to_yz(0.778, 0.305), [0.84, 0.85, 0.87, 0.92]),
    ("utility", *_uv_to_yz(0.826, 0.305), [0.84, 0.85, 0.87, 0.92]),
    # Top-right utility & Run Control cluster (5)
    ("default", *_uv_to_yz(0.899, 0.195), [0.46, 0.68, 0.98, 0.92]),
    ("single", *_uv_to_yz(0.958, 0.195), [0.84, 0.85, 0.87, 0.92]),
    ("help", *_uv_to_yz(0.894, 0.305), [0.84, 0.85, 0.87, 0.92]),
    ("run_stop", *_uv_to_yz(0.948, 0.305), [0.84, 0.85, 0.87, 0.92]),
    ("auto", *_uv_to_yz(0.938, 0.392), [0.24, 0.52, 0.98, 0.92]),
    # Vertical section (4)
    ("ch1", *_uv_to_yz(0.665, 0.595), [0.96, 0.84, 0.22, 0.92]),
    ("math", *_uv_to_yz(0.713, 0.542), [0.86, 0.87, 0.88, 0.92]),
    ("ref", *_uv_to_yz(0.709, 0.642), [0.86, 0.87, 0.88, 0.92]),
    ("ch2", *_uv_to_yz(0.758, 0.595), [0.82, 0.66, 0.92, 0.92]),
    # Horizontal & Trigger section (4)
    ("hori_menu", *_uv_to_yz(0.849, 0.576), [0.86, 0.87, 0.88, 0.92]),
    ("trig_menu", *_uv_to_yz(0.929, 0.474), [0.86, 0.87, 0.88, 0.92]),
    ("set50", *_uv_to_yz(0.921, 0.548), [0.86, 0.87, 0.88, 0.92]),
    ("force", *_uv_to_yz(0.916, 0.625), [0.86, 0.87, 0.88, 0.92]),
)
ALL8_KNOB_SPECS = (
    # 3 large rotary knobs
    ("volts", *_uv_to_yz(0.665, 0.455), 0.011, 0.009, [0.96, 0.84, 0.20, 1.0]),
    ("volts_ch2", *_uv_to_yz(0.768, 0.455), 0.011, 0.009, [0.80, 0.56, 0.90, 1.0]),
    ("sec", *_uv_to_yz(0.858, 0.455), 0.011, 0.009, [0.75, 0.78, 0.82, 1.0]),
    # 5 small rotary knobs
    ("intensity", *_uv_to_yz(0.680, 0.290), 0.007, 0.007, [0.70, 0.74, 0.78, 1.0]),
    ("pos", *_uv_to_yz(0.665, 0.715), 0.007, 0.007, [0.96, 0.84, 0.20, 1.0]),
    ("pos_ch2", *_uv_to_yz(0.760, 0.715), 0.007, 0.007, [0.80, 0.56, 0.90, 1.0]),
    ("hori_pos", *_uv_to_yz(0.852, 0.715), 0.007, 0.007, [0.75, 0.78, 0.82, 1.0]),
    ("trig_level", *_uv_to_yz(0.926, 0.715), 0.007, 0.007, [0.75, 0.78, 0.82, 1.0]),
)
HELD_OUT_BUTTONS = ("ch2", "run_stop", "soft3", "hori_menu")
HARD_GAP_BUTTONS = ("ch1", "ch2", "math", "ref", "hori_menu", "trig_menu", "set50", "force", "measure")

# Retracted level elbow-up origin for +14.5 cm elevated scope (matches r10c teacher, j6=1.45)
DEFAULT_CTRL = np.array(
    [-0.14, -0.52, 0.46, 0.06, -0.14, 1.45, 1.15, 0.48, 0.0, 1.55, 1.55, 1.55],
    dtype=float,
)


def _attach_adapter(spec_y1: mujoco.MjSpec, link6_body, tool_quat: list[float]) -> None:
    pa_path = ADAPTER_MODELS / "y1_base_flange.stl"
    pb_path = ADAPTER_MODELS / "o6_riser_mount.stl"
    spec_y1.assets[pa_path.name] = pa_path.read_bytes()
    spec_y1.assets[pb_path.name] = pb_path.read_bytes()
    spec_y1.add_mesh(name="adapter_piece_a", file=pa_path.name, scale=[0.001, 0.001, 0.001])
    spec_y1.add_mesh(name="adapter_piece_b", file=pb_path.name, scale=[0.001, 0.001, 0.001])

    ad = link6_body.add_body(name="y1_o6_adapter", pos=[Y1_LINK6_FACE_X, 0.0, 0.0], quat=tool_quat)
    ad.mass, ad.ipos, ad.inertia = 0.056, [0.0, 0.0, 0.023], [1.8e-5, 1.8e-5, 1.4e-5]
    for nm, mesh, pos, rgba in (
        ("geom_adapter_a", "adapter_piece_a", [0.0, 0.0, 0.0], [0.22, 0.50, 0.78, 1.0]),
        ("geom_adapter_b", "adapter_piece_b", [0.0, 0.0, 0.010], [0.90, 0.56, 0.18, 1.0]),
    ):
        g = ad.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=pos, rgba=rgba)
        g.contype, g.conaffinity = 0, 0
    plug = ad.add_geom(name="geom_xt30_plug", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.0059, 0.0, 0.035], size=[0.0039, 0.0075, 0.011], rgba=[0.85, 0.18, 0.15, 1.0])
    plug.contype, plug.conaffinity = 0, 0
    for nm, ft in (
        ("geom_xt30_cable1", [-0.0059, 0.0, 0.024, -0.016, 0.0, 0.022]),
        ("geom_xt30_cable2", [-0.016, 0.0, 0.022, -0.038, 0.0, 0.022]),
    ):
        c = ad.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=ft, size=[0.0030, 0.0, 0.0], rgba=[0.78, 0.12, 0.12, 1.0])
        c.contype, c.conaffinity = 0, 0
    # Legacy guessed wrist camera pose moved to link6_body in build_y1_o6_model using data/handeye/active.json


def _load_o6_spec() -> tuple[mujoco.MjSpec, dict[str, bytes]]:
    o6_dir = O6_URDF.parent
    assets = {p.name: p.read_bytes() for p in (o6_dir / "meshes/collision").glob("*.obj")}
    urdf_txt = O6_URDF.read_text(encoding="utf-8")
    urdf_patched = urdf_txt.replace(
        '<robot name="linkerhand_o6_right">',
        '<robot name="linkerhand_o6_right"><mujoco><compiler discardvisual="true" fusestatic="false" balanceinertia="true"/></mujoco>',
    )
    urdf_patched = re.sub(r'filename="([^"]+)"', lambda m: f'filename="{Path(m.group(1)).name}"', urdf_patched)
    spec_o6 = mujoco.MjSpec.from_string(urdf_patched, assets=assets)
    for j in spec_o6.joints:
        j.armature = 0.01
        _set_jparam(j, "damping", 0.2)
    for g in spec_o6.geoms:
        g.contype, g.conaffinity = 1, 2
        g.solref = [-5000.0, -150.0]
        g.rgba = [0.22, 0.25, 0.30, 1.0]
    spec_o6.body("rh_index_distal").add_site(name="site_index_tip", pos=[0.0146, 0.0001, 0.0373], size=[0.0035, 0.0, 0.0], rgba=[0.1, 0.9, 0.25, 0.85])
    spec_o6.body("rh_thumb_distal").add_site(name="site_thumb_tip", pos=[0.0, 0.0, 0.036], size=[0.004, 0.0, 0.0], rgba=[0.95, 0.6, 0.1, 0.85])
    return spec_o6, assets


def _add_panel_quad(spec_y1: mujoco.MjSpec, scope_body) -> None:
    """Create a UV-mapped OBJ quad at X=SCOPE_X_FRONT displaying the real SDS 1102A photo."""
    x = SCOPE_X_FRONT - 0.0005
    obj = (
        f"v {x:.5f} {SCOPE_Y_MAX:.5f} {SCOPE_Z_MAX:.5f}\n"
        f"v {x:.5f} {SCOPE_Y_MIN:.5f} {SCOPE_Z_MAX:.5f}\n"
        f"v {x:.5f} {SCOPE_Y_MIN:.5f} {SCOPE_Z_MIN:.5f}\n"
        f"v {x:.5f} {SCOPE_Y_MAX:.5f} {SCOPE_Z_MIN:.5f}\n"
        "vt 0.0 1.0\nvt 1.0 1.0\nvt 1.0 0.0\nvt 0.0 0.0\n"
        "vn -1.0 0.0 0.0\n"
        "f 1/1/1 4/4/1 3/3/1\n"
        "f 1/1/1 3/3/1 2/2/1\n"
    ).encode("utf-8")
    spec_y1.assets["sds1102a_panel.obj"] = obj
    spec_y1.add_mesh(name="sds1102a_panel_quad", file="sds1102a_panel.obj", inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec_y1.assets[PANEL_TEX.name] = PANEL_TEX.read_bytes()
    tex = spec_y1.add_texture(name="sds_panel_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=PANEL_TEX.name)
    mat = spec_y1.add_material(name="sds_panel_mat", specular=0.1, shininess=0.1)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    face = scope_body.add_geom(name="scope_photo_face", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="sds1102a_panel_quad", material=mat.name)
    face.contype, face.conaffinity = 0, 0


def _add_oscilloscope(spec_y1: mujoco.MjSpec, layout: str = "3btn") -> None:
    """Add 1:1 SIGLENT SDS 1102A chassis, real photo face, and buttons/knobs for layout='3btn' or 'all24'."""
    if layout not in ("3btn", "all24"):
        raise ValueError(f"Unknown oscilloscope layout: {layout}")
    btn_specs = BUTTON_SPECS if layout == "3btn" else ALL24_BUTTON_SPECS
    knob_specs = KNOB_SPECS if layout == "3btn" else ALL8_KNOB_SPECS
    btn_x = SCOPE_X_FRONT - 0.002 if layout == "3btn" else SCOPE_X_FRONT - 0.0035
    btn_half = [0.005, 0.0085, 0.0055] if layout == "3btn" else [0.0055, 0.0058, 0.0042]

    yc = 0.5 * (SCOPE_Y_MAX + SCOPE_Y_MIN)
    zc = 0.5 * (SCOPE_Z_MAX + SCOPE_Z_MIN)
    xc = SCOPE_X_FRONT + SCOPE_D * 0.5

    scope = spec_y1.worldbody.add_body(name="oscilloscope", pos=[0.0, 0.0, 0.0])
    # Wooden workbench riser supporting the scope so CH1 sits at Z = 0.110 m
    riser = scope.add_geom(name="scope_riser", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[xc, yc, SCOPE_Z_MIN * 0.5], size=[SCOPE_D * 0.56, SCOPE_W * 0.54, SCOPE_Z_MIN * 0.5], rgba=[0.74, 0.60, 0.42, 1.0])
    riser.contype, riser.conaffinity = 2, 1
    riser.solref = [-5000.0, -150.0]
    chassis = scope.add_geom(name="scope_chassis", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[xc, yc, zc], size=[SCOPE_D * 0.5, SCOPE_W * 0.5, SCOPE_H * 0.5], rgba=[0.88, 0.89, 0.90, 1.0])
    chassis.contype, chassis.conaffinity = 2, 1
    chassis.solref = [-5000.0, -150.0]
    if PANEL_TEX.exists():
        _add_panel_quad(spec_y1, scope)

    # Physical spring-loaded tactile buttons (slide along +X, direct K=5000 N/m contact)
    for key, y, z, rgba in btn_specs:
        b = scope.add_body(name=f"btn_{key}", pos=[btn_x, y, z])
        b.mass, b.inertia = 0.015, [1e-6, 1e-6, 1e-6]
        j = b.add_joint(name=f"j_btn_{key}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1.0, 0.0, 0.0], range=[0.0, 0.0045])
        _set_jparam(j, "stiffness", 250.0)
        _set_jparam(j, "damping", 3.0)
        j.armature = 0.005
        cap = b.add_geom(name=f"g_btn_{key}", type=mujoco.mjtGeom.mjGEOM_BOX, size=btn_half, rgba=rgba, friction=[1.0, 0.02, 0.002])
        cap.contype, cap.conaffinity = 2, 1
        cap.solref = [-5000.0, -150.0]
        b.add_site(name=f"site_btn_{key}", pos=[-btn_half[0], 0.0, 0.0], size=[0.0022, 0.0, 0.0], rgba=[1.0, 0.15, 0.15, 0.65])

    # Physical rotatable knobs (hinge about +X)
    k_quat = [math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0]
    for key, y, z, rad, hlen, ring_rgba in knob_specs:
        kb = scope.add_body(name=f"knob_{key}", pos=[SCOPE_X_FRONT - hlen - 0.001, y, z])
        kb.mass, kb.inertia = 0.025, [2e-6, 2e-6, 2e-6]
        kj = kb.add_joint(name=f"j_knob_{key}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1.0, 0.0, 0.0], range=[-3.1416, 3.1416])
        _set_jparam(kj, "damping", 0.015)
        kj.frictionloss, kj.armature = 0.004, 0.0005
        cyl = kb.add_geom(name=f"g_knob_{key}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, quat=k_quat, size=[rad, hlen, 0.0], rgba=[0.90, 0.91, 0.92, 1.0], friction=[1.4, 0.03, 0.003])
        cyl.contype, cyl.conaffinity = 2, 1
        cyl.solref = [-5000.0, -150.0]
        ring = kb.add_geom(name=f"g_knob_ring_{key}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[hlen - 0.001, 0.0, 0.0], quat=k_quat, size=[rad + 0.0018, 0.0015, 0.0], rgba=ring_rgba)
        ring.contype, ring.conaffinity = 0, 0
        ptr = kb.add_geom(name=f"g_knob_ptr_{key}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-hlen - 0.0005, 0.0, rad * 0.45], size=[0.0012, 0.0013, rad * 0.40], rgba=[0.18, 0.22, 0.28, 1.0])
        ptr.contype, ptr.conaffinity = 0, 0
        kb.add_site(name=f"site_knob_{key}", pos=[-hlen, 0.0, 0.0], size=[0.0025, 0.0, 0.0], rgba=[0.1, 0.85, 1.0, 0.7])


def build_y1_o6_model(
    include_adapter: bool = True,
    include_oscilloscope: bool = True,
    layout: str = "3btn",
) -> mujoco.MjModel:
    """Compile the full Y1 + Ø57 mm adapter + O6 Right Hand + SDS 1102A MuJoCo model."""
    spec_y1 = mujoco.MjSpec.from_file(str(Y1_XML))
    # Prevent worldbody base_link.STL from friction-locking child link1.STL; collide cleanly with scope (contype=2)
    for g in spec_y1.geoms:
        g.contype, g.conaffinity = 1, 2
    # Critically damped compliant cobot joint impedance & gravity compensation for zero-overshoot tactile control
    y1_damping = (22.0, 22.0, 16.0, 7.0, 4.0, 2.5)
    for idx_j, kd in enumerate(y1_damping, start=1):
        _set_jparam(spec_y1.joint(f"joint{idx_j}"), "damping", kd)
    for b in spec_y1.bodies[1:]:
        b.gravcomp = 1.0
    # Compliant cobot joint impedance gains kp (N*m/rad) & torque limits (N*m) for Y1 joint1..joint6
    y1_kp = (600.0, 600.0, 500.0, 240.0, 140.0, 100.0)
    y1_torque_limits = (30.0, 30.0, 25.0, 12.0, 8.0, 5.0)
    for act, kp, tlim in zip(spec_y1.actuators, y1_kp, y1_torque_limits):
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.forcelimited = True
        act.forcerange = [-tlim, tlim]
    spec_y1.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec_y1.option.timestep = 0.002
    spec_y1.visual.global_.offwidth, spec_y1.visual.global_.offheight = 1280, 720
    spec_y1.visual.headlight.ambient, spec_y1.visual.headlight.diffuse = [0.36, 0.36, 0.38], [0.42, 0.42, 0.42]

    tool_quat = [math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0]
    link6_body = spec_y1.body("link6")
    if include_adapter:
        _attach_adapter(spec_y1, link6_body, tool_quat)
        o6_x = Y1_LINK6_FACE_X + ADAPTER_STACK_H - O6_BOSS_H
    else:
        o6_x = Y1_LINK6_FACE_X - O6_BOSS_H

    spec_o6, o6_assets = _load_o6_spec()
    for b in spec_o6.bodies[1:]:
        b.gravcomp = 1.0
    frame = link6_body.add_frame()
    frame.pos, frame.quat = [o6_x, 0.0, 0.0], tool_quat
    spec_y1.attach(spec_o6, prefix="o6_", frame=frame)
    spec_y1.assets.update(o6_assets)

    for jname, lo, hi in ACTIVE_O6_JOINTS:
        act = spec_y1.add_actuator()
        act.name, act.target = f"act_{jname}", jname
        act.trntype, act.dyntype = mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtDyn.mjDYN_NONE
        act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0], act.biasprm[1] = 6.0, -6.0
        act.ctrlrange, act.forcerange = [lo, hi], [-2.5, 2.5]
    for slave, master, mult in MIMIC_O6_JOINTS:
        eq = spec_y1.add_equality()
        eq.type, eq.name1, eq.name2, eq.data[0], eq.data[1] = mujoco.mjtEq.mjEQ_JOINT, slave, master, 0.0, mult
    # Real D435i hand-eye calibrated wrist camera (source: data/handeye/active.json)
    link6_body.add_camera(
        name="cam_wrist_d435i",
        pos=[0.0490, 0.0441, 0.0685],
        xyaxes=[-0.0116, -0.9999, 0.0068, 0.3003, 0.0030, 0.9539],
        fovy=43.02,
    )
    if include_oscilloscope:
        _add_oscilloscope(spec_y1, layout=layout)
        # Third-person Orbbec Gemini Max (Yahboom edition, 0.25-2.5 m valid depth) at right_side_high (dist 39.1 cm, max_blind 0.9%)
        bench_pos = [0.120, -0.310, 0.285 + SCOPE_RISER_DZ]
        spec_y1.worldbody.add_camera(
            name="cam_bench_d435i",
            pos=bench_pos,
            xyaxes=_cam_xyaxes(bench_pos, [0.373, -0.050, 0.140 + SCOPE_RISER_DZ]),
            fovy=42.0,
        )

    spec_y1.worldbody.add_light(pos=[0.8, -1.0, 1.6], dir=[-0.4, 0.5, -0.8], diffuse=[0.55, 0.55, 0.55])
    spec_y1.worldbody.add_light(pos=[-0.6, 0.6, 1.2], dir=[0.6, -0.3, -0.7], diffuse=[0.42, 0.42, 0.42])
    tex = spec_y1.add_texture(name="desk_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.90, 0.86, 0.80], rgb2=[0.85, 0.81, 0.74], width=256, height=256)
    mat = spec_y1.add_material(name="desk_mat")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB], mat.texrepeat = tex.name, [6.0, 6.0]
    floor = spec_y1.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2.0, 2.0, 0.01], material=mat.name)
    floor.contype, floor.conaffinity = 0, 0
    return spec_y1.compile()


def _run_check() -> None:
    from PIL import Image

    model = build_y1_o6_model(include_adapter=True, include_oscilloscope=True)
    data = mujoco.MjData(model)
    arm_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 7)]
    hand_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn, _, _ in ACTIVE_O6_JOINTS]
    act_qadr = np.array([model.jnt_qposadr[j] for j in arm_jids + hand_jids], dtype=int)
    data.qpos[act_qadr] = DEFAULT_CTRL
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT:
            s_q = model.jnt_qposadr[int(model.eq_obj1id[i])]
            m_q = model.jnt_qposadr[int(model.eq_obj2id[i])]
            data.qpos[s_q] = float(model.eq_data[i, 0] + model.eq_data[i, 1] * data.qpos[m_q])
    data.ctrl[:] = DEFAULT_CTRL
    for _ in range(500):
        mujoco.mj_step(model, data)

    finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
    max_qvel = float(np.max(np.abs(data.qvel)))
    idx_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "o6_site_index_tip")
    p_idx = data.site_xpos[idx_id]
    print(f"COMPILED: nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}, neq={model.neq}")
    print(f"SIM 500 STEPS: finite={finite}, max_qvel={max_qvel:.4f} rad/s, index_tip={np.round(p_idx, 4).tolist()}")
    for key in ("ch1", "default", "auto"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"site_btn_{key}")
        print(f"  dist(index_tip -> btn_{key:7s}) = {np.linalg.norm(data.site_xpos[sid] - p_idx)*1000:5.1f} mm  pos={np.round(data.site_xpos[sid], 3).tolist()}")
    for key in ("volts", "sec", "pos"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"site_knob_{key}")
        print(f"  dist(index_tip -> knob_{key:5s}) = {np.linalg.norm(data.site_xpos[sid] - p_idx)*1000:5.1f} mm  pos={np.round(data.site_xpos[sid], 3).tolist()}")
    assert finite and max_qvel < 0.5

    r = mujoco.Renderer(model, height=480, width=640)
    cam1 = mujoco.MjvCamera(); cam1.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam1.lookat[:] = [0.22, 0.02, 0.16]; cam1.distance = 0.88; cam1.azimuth = -58.0; cam1.elevation = -16.0
    r.update_scene(data, camera=cam1); im1 = r.render().copy()
    cam2 = mujoco.MjvCamera(); cam2.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam2.lookat[:] = [0.36, 0.00, 0.13]; cam2.distance = 0.32; cam2.azimuth = -22.0; cam2.elevation = -6.0
    r.update_scene(data, camera=cam2); im2 = r.render().copy()
    r.close()
    canvas = Image.new("RGB", (1280, 480))
    canvas.paste(Image.fromarray(im1), (0, 0)); canvas.paste(Image.fromarray(im2), (640, 0))
    out_png = LAB_DIR / "y1_o6_sim_preview.png"
    canvas.save(out_png)
    print(f"Saved preview: {out_png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    if ap.parse_args().check:
        _run_check()
    else:
        build_y1_o6_model()
        print("Model built OK.")
