"""Optimized parametric 2-piece cylindrical-window adapter: Y1 link6 -> LinkerHand O6 Right.

Refinements over initial v1:
  - OD Ø64 -> Ø57.0 mm (100% flush with Y1 link6, no mushroom overhang)
  - Joining bolts moved from 0/90/180/270° (M4) to ±18°/±108° (M3, PCD Ø48) so the
    -X cable exit window sits over a smooth, screw-free flange
  - Bottom embedded M3 hex-nut traps (3D-print friendly, no heat-set inserts required)
  - Height shortened 56.0 -> 46.0 mm with a Ø24 mm blind plug-drop pocket (3 mm floor),
    keeping 37.0 mm clear cavity (43.0 mm from O6 base face to pocket floor)
  - Smooth wrist-taper crown (Ø40.6 -> Ø37.0 mm) blending into O6's Ø35 mm wrist
  - Includes 16 DIN fastener envelopes verified for zero interference
"""

from __future__ import annotations

import ctypes
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

_SKLEARN_MSVCP = Path(r"D:\program\python3.12\Lib\site-packages\sklearn\.libs\msvcp140.dll")
if _SKLEARN_MSVCP.exists():
    ctypes.CDLL(str(_SKLEARN_MSVCP))

import numpy as np  # noqa: E402
from build123d import (  # noqa: E402
    Align,
    BuildLine,
    BuildPart,
    BuildSketch,
    Circle,
    Compound,
    Cone,
    Cylinder,
    GeomType,
    Locations,
    Mode,
    Plane,
    Polygon,
    Polyline,
    RectangleRounded,
    chamfer,
    export_step,
    export_stl,
    extrude,
    fillet,
    make_face,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
Y1_LINK6_STL = PROJECT_ROOT / "robot_sdk/repos/y1_sdk_ros1_noetic/src/y1_description/meshes/link6.STL"
O6_BASE_GLB = (
    PROJECT_ROOT
    / "robot_sdk/repos/linkerhand-urdf/O6/right/meshes/visual/rh_hand_base_link_vis.glb"
)
JOIN_ANGLES_DEG = (18.0, -18.0, 108.0, -108.0)


@dataclass(frozen=True)
class AdapterParams:
    """All dimensions in millimeters. Edit after caliper check and re-run to regenerate."""

    # Shared interface (Piece A <-> Piece B) at Z = 10.0 mm
    flange_od: float = 57.0  # 100% flush with Y1 link6 Ø57.0 mm
    piece_a_thickness: float = 10.0
    join_pcd: float = 48.0
    join_clear_d: float = 3.4  # M3 clearance in both Piece A and Piece B
    m3_nut_af: float = 5.8  # DIN 934 M3 S=5.5 + 0.3 mm print clearance
    m3_nut_pocket_depth: float = 2.8  # Nut height 2.4 mm sits 0.4 mm recessed

    # Piece A: Y1 base flange (Z = -3.0 .. +12.5 mm; contact face Z = 0.0)
    piece_a_chamfer: float = 0.4
    y1_spigot_d: float = 29.6  # Slip-fit into Y1 link6 Ø30.0 x 7.5 mm recess
    y1_spigot_h: float = 3.0
    y1_spigot_chamfer: float = 0.8
    plug_pocket_d: float = 24.0
    plug_pocket_floor_z: float = 3.0  # 3.0 mm insulating floor above Y1 metal
    y1_pcd: float = 38.0
    y1_clear_d: float = 4.5  # M4 clearance
    y1_cbore_d: float = 8.0  # DIN 912 M4 head Ø7.0 + 1.0 clearance
    y1_cbore_depth: float = 5.0  # Head height 4.0 -> 1.0 below top face

    # Piece A segmented centering tabs (Z = 10.0 .. 12.5 mm)
    tab_inner_r: float = 14.0
    tab_outer_r: float = 17.2  # OD = Ø34.4 vs Piece B bore Ø34.8 mm
    tab_height: float = 2.5
    tab_half_angle_deg: float = 12.0
    tab_chamfer: float = 0.5

    # Piece B: O6 riser mount (Z_local = 0.0 .. 36.0 mm; assembly Z = 10.0 .. 46.0 mm)
    piece_b_flange_t: float = 6.5
    piece_b_flange_chamfer: float = 0.8
    barrel_od: float = 40.6  # R = 20.3 mm (wall = 2.9 mm)
    barrel_inner_d: float = 34.8  # R = 17.4 mm (clears O6 M3 heads R_max=16.89)
    barrel_root_fillet: float = 0.8  # Clears M3 heads at R_inner = 21.25 mm
    barrel_cyl_top_z: float = 32.0  # Tapered crown Z_local = 32.0 .. 36.0
    crown_top_od: float = 37.0  # Smooth blend into O6 Ø35 mm wrist
    crown_top_chamfer: float = 0.5
    cavity_height: float = 30.0  # +7.0 mm in Piece A = 37.0 mm clear plug cavity
    top_plate_t: float = 6.0  # Total Piece B height = 36.0 mm

    # Screw-free side cable window on -X side (aligned with O6 XT30 socket)
    window_width: float = 22.0
    window_z_min: float = 7.5  # Smooth screw-free flange right below
    window_z_max: float = 29.0
    window_corner_r: float = 5.0

    # O6 right-hand mounting pattern (20 x 20 mm square, 4 x M3)
    o6_hole_half_span: float = 10.0
    o6_clear_d: float = 3.4
    o6_boss_pocket_d: float = 5.4
    o6_boss_pocket_depth: float = 2.2

    # XT30(2+2) top pass-through slot (12.5 x 15.6 mm, >= 1.18 mm wall to O6 boss pockets)
    slot_x_min: float = -8.5
    slot_x_max: float = 4.0
    slot_y_half: float = 7.8
    slot_corner_r: float = 3.0

    @property
    def piece_b_total_h(self) -> float:
        return self.cavity_height + self.top_plate_t

    @property
    def total_stack_h(self) -> float:
        return self.piece_a_thickness + self.piece_b_total_h

    @property
    def clear_cavity_h(self) -> float:
        return self.piece_a_thickness + self.cavity_height - self.plug_pocket_floor_z


def _circle_edges(edges, target_r: float, target_z: float | None = None, tol: float = 0.25):
    out = edges.filter_by(GeomType.CIRCLE).filter_by(lambda e: abs(e.radius - target_r) < tol)
    if target_z is not None:
        out = out.filter_by(lambda e: abs(e.bounding_box().center().Z - target_z) < 0.08)
    return out


def _hex_sketch_flat_outward(cx: float, cy: float, af: float, angle_deg: float) -> None:
    """Draw a regular hexagon with a flat face oriented radially outward."""
    r_circum = af / math.sqrt(3.0)
    rot = math.radians(angle_deg)
    pts = [
        (cx + r_circum * math.cos(rot + math.radians(30.0 + 60.0 * k)), cy + r_circum * math.sin(rot + math.radians(30.0 + 60.0 * k)))
        for k in range(6)
    ]
    Polygon(*pts, align=None)


def _make_centering_tabs(p: AdapterParams):
    with BuildPart() as tabs:
        with BuildSketch(Plane.XY.offset(p.piece_a_thickness)):
            Circle(radius=p.tab_outer_r)
            Circle(radius=p.tab_inner_r, mode=Mode.SUBTRACT)
        extrude(amount=p.tab_height)
        cut_half = 45.0 - p.tab_half_angle_deg
        wedge_r = p.tab_outer_r + 2.0
        for center_deg in (45.0, 135.0, 225.0, 315.0):
            with BuildSketch(Plane.XY.offset(p.piece_a_thickness - 0.1)):
                pts = [(0.0, 0.0)]
                for a in np.linspace(center_deg - cut_half, center_deg + cut_half, 16):
                    rad = math.radians(float(a))
                    pts.append((wedge_r * math.cos(rad), wedge_r * math.sin(rad)))
                with BuildLine():
                    Polyline(*pts, close=True)
                make_face()
            extrude(amount=p.tab_height + 0.5, mode=Mode.SUBTRACT)
        top_edges = tabs.edges().filter_by(lambda e: e.bounding_box().min.Z > p.piece_a_thickness + p.tab_height - 0.05)
        chamfer(top_edges, length=p.tab_chamfer)
    return tabs.part


def build_piece_a(p: AdapterParams):
    """Build Piece A (y1_base_flange, Ø57 flush, plug pocket, M3 hex-nut traps)."""
    with BuildPart() as part:
        Cylinder(radius=p.flange_od / 2.0, height=p.piece_a_thickness, align=(Align.CENTER, Align.CENTER, Align.MIN))
        chamfer(_circle_edges(part.edges(), p.flange_od / 2.0, 0.0), length=p.piece_a_chamfer)
        chamfer(_circle_edges(part.edges(), p.flange_od / 2.0, p.piece_a_thickness), length=p.piece_a_chamfer)

        with Locations((0.0, 0.0, -p.y1_spigot_h)):
            Cylinder(radius=p.y1_spigot_d / 2.0, height=p.y1_spigot_h, align=(Align.CENTER, Align.CENTER, Align.MIN))
        chamfer(_circle_edges(part.edges(), p.y1_spigot_d / 2.0, -p.y1_spigot_h), length=p.y1_spigot_chamfer)

        # Closed-floor central plug-drop pocket (insulating 3 mm floor over Y1 metal)
        with Locations((0.0, 0.0, p.plug_pocket_floor_z)):
            Cylinder(
                radius=p.plug_pocket_d / 2.0,
                height=p.piece_a_thickness - p.plug_pocket_floor_z + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 4 x Y1 M4 mounting holes (45/135/225/315 deg)
        y1_r = p.y1_pcd / 2.0
        for deg in (45.0, 135.0, 225.0, 315.0):
            x, y = y1_r * math.cos(math.radians(deg)), y1_r * math.sin(math.radians(deg))
            with Locations((x, y, -1.0)):
                Cylinder(radius=p.y1_clear_d / 2.0, height=p.piece_a_thickness + 2.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
            with Locations((x, y, p.piece_a_thickness - p.y1_cbore_depth)):
                Cylinder(radius=p.y1_cbore_d / 2.0, height=p.y1_cbore_depth + 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

        # 4 x M3 joining holes + bottom hex-nut pockets at ±18°/±108° (clears -X window)
        jr = p.join_pcd / 2.0
        for deg in JOIN_ANGLES_DEG:
            x, y = jr * math.cos(math.radians(deg)), jr * math.sin(math.radians(deg))
            with Locations((x, y, -1.0)):
                Cylinder(radius=p.join_clear_d / 2.0, height=p.piece_a_thickness + 2.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
            with BuildSketch(Plane.XY.offset(-0.1)):
                _hex_sketch_flat_outward(x, y, p.m3_nut_af, deg)
            extrude(amount=p.m3_nut_pocket_depth + 0.1, mode=Mode.SUBTRACT)

    return part.part + _make_centering_tabs(p)


def build_piece_b(p: AdapterParams):
    """Build Piece B (o6_riser_mount, Z_local = 0 .. 36 mm) with tapered wrist crown."""
    total_h = p.piece_b_total_h
    slot_w = p.slot_x_max - p.slot_x_min
    slot_cx = 0.5 * (p.slot_x_min + p.slot_x_max)
    win_h = p.window_z_max - p.window_z_min
    win_cz = 0.5 * (p.window_z_min + p.window_z_max)

    with BuildPart() as part:
        Cylinder(radius=p.flange_od / 2.0, height=p.piece_b_flange_t, align=(Align.CENTER, Align.CENTER, Align.MIN))
        chamfer(_circle_edges(part.edges(), p.flange_od / 2.0), length=p.piece_b_flange_chamfer)

        with Locations((0.0, 0.0, p.piece_b_flange_t)):
            Cylinder(radius=p.barrel_od / 2.0, height=p.barrel_cyl_top_z - p.piece_b_flange_t, align=(Align.CENTER, Align.CENTER, Align.MIN))
        fillet(_circle_edges(part.edges(), p.barrel_od / 2.0, p.piece_b_flange_t), radius=p.barrel_root_fillet)

        # Smooth wrist-taper crown blending Ø40.6 -> Ø37.0 mm
        with Locations((0.0, 0.0, p.barrel_cyl_top_z)):
            Cone(
                bottom_radius=p.barrel_od / 2.0,
                top_radius=p.crown_top_od / 2.0,
                height=total_h - p.barrel_cyl_top_z,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
        chamfer(_circle_edges(part.edges(), p.crown_top_od / 2.0, total_h), length=p.crown_top_chamfer)

        # Inner plug-redundancy cavity
        with Locations((0.0, 0.0, -1.0)):
            Cylinder(radius=p.barrel_inner_d / 2.0, height=p.cavity_height + 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

        # 4 x M3 joining clearance holes at ±18°/±108° (smooth screw-free -X flange!)
        jr = p.join_pcd / 2.0
        for deg in JOIN_ANGLES_DEG:
            x, y = jr * math.cos(math.radians(deg)), jr * math.sin(math.radians(deg))
            with Locations((x, y, -1.0)):
                Cylinder(radius=p.join_clear_d / 2.0, height=p.piece_b_flange_t + 2.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

        # Screw-free -X side cable window stopping at X = -12.5 (clears inner barrel at Y=±11, no thin lip)
        win_plane = Plane.YZ.offset(-p.barrel_od / 2.0 - 4.0)
        with BuildSketch(win_plane):
            with Locations((0.0, win_cz)):
                RectangleRounded(width=p.window_width, height=win_h, radius=p.window_corner_r)
        extrude(amount=p.barrel_od / 2.0 + 4.0 - 12.5, mode=Mode.SUBTRACT)

        # 4 x O6 M3 clearance holes + top Ø5.4x2.2 boss relief pockets
        hs = p.o6_hole_half_span
        for sx in (-hs, hs):
            for sy in (-hs, hs):
                with Locations((sx, sy, p.cavity_height - 1.0)):
                    Cylinder(radius=p.o6_clear_d / 2.0, height=p.top_plate_t + 2.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
                with Locations((sx, sy, total_h - p.o6_boss_pocket_depth)):
                    Cylinder(radius=p.o6_boss_pocket_d / 2.0, height=p.o6_boss_pocket_depth + 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

        with BuildSketch(Plane.XY.offset(p.cavity_height - 1.0)):
            with Locations((slot_cx, 0.0)):
                RectangleRounded(width=slot_w, height=2.0 * p.slot_y_half, radius=p.slot_corner_r)
        extrude(amount=p.top_plate_t + 2.0, mode=Mode.SUBTRACT)

    return part.part


def build_hardware_envelopes(p: AdapterParams) -> tuple[Compound, list[tuple[str, object]]]:
    """Build all 16 DIN fastener envelopes (heads, shanks, and hex nuts) in assembly coords."""
    items: list[tuple[str, object]] = []
    y1_r = p.y1_pcd / 2.0
    for deg in (45.0, 135.0, 225.0, 315.0):
        x, y = y1_r * math.cos(math.radians(deg)), y1_r * math.sin(math.radians(deg))
        with BuildPart() as s:
            with Locations((x, y, 5.0)):
                Cylinder(radius=3.5, height=4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            with Locations((x, y, -5.0)):
                Cylinder(radius=2.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        items.append((f"y1_m4x10_{int(deg)}", s.part))

    jr = p.join_pcd / 2.0
    z_head = p.piece_a_thickness + p.piece_b_flange_t
    for deg in JOIN_ANGLES_DEG:
        x, y = jr * math.cos(math.radians(deg)), jr * math.sin(math.radians(deg))
        with BuildPart() as s:
            with Locations((x, y, z_head)):
                Cylinder(radius=2.75, height=3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            with Locations((x, y, 0.5)):
                Cylinder(radius=1.5, height=z_head - 0.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
        items.append((f"join_m3x16_{int(deg)}", s.part))
        with BuildPart() as n:
            with BuildSketch(Plane.XY.offset(0.4)):
                _hex_sketch_flat_outward(x, y, 5.5, deg)
            extrude(amount=2.4)
        items.append((f"join_m3_nut_{int(deg)}", n.part))

    hs = p.o6_hole_half_span
    z_ceil = p.piece_a_thickness + p.cavity_height
    for sx in (-hs, hs):
        for sy in (-hs, hs):
            with BuildPart() as s:
                with Locations((sx, sy, z_ceil - 3.0)):
                    Cylinder(radius=2.75, height=3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
                with Locations((sx, sy, z_ceil)):
                    Cylinder(radius=1.5, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            items.append((f"o6_m3x8_{int(sx)}_{int(sy)}", s.part))

    return Compound(label="hardware_envelopes", children=[o for _, o in items]), items


def _write_binary_stl(path: Path, tris_mm: np.ndarray) -> None:
    tris = np.asarray(tris_mm, dtype=np.float32)
    norms = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norms = np.divide(norms, np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-12))
    header = b"Generated mm reference STL" + b"\x00" * (80 - 26)
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v0", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("attr", "<u2")])
    rec["n"], rec["v0"], rec["v1"], rec["v2"] = norms, tris[:, 0], tris[:, 1], tris[:, 2]
    with path.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


def _read_binary_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    ntri = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data, offset=84, count=ntri, dtype=[("n", "<f4", 3), ("v0", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("attr", "<u2")])
    return np.stack([rec["v0"], rec["v1"], rec["v2"]], axis=1).astype(np.float64)


def _read_glb_tris_m(glb_path: Path) -> np.ndarray:
    glb = glb_path.read_bytes()
    jlen, _ = struct.unpack("<I4s", glb[12:20])
    gltf = json.loads(glb[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    blen, _ = struct.unpack("<I4s", glb[bin_off : bin_off + 8])
    bin_data = glb[bin_off + 8 : bin_off + 8 + blen]

    def read_acc(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        cnt = acc["count"]
        stride = bv.get("byteStride", np.dtype(dt).itemsize * nc)
        if stride == np.dtype(dt).itemsize * nc:
            arr = np.frombuffer(bin_data, dtype=dt, count=cnt * nc, offset=offset)
            return arr.reshape((cnt, nc)) if nc > 1 else arr
        out = np.empty((cnt, nc), dtype=dt)
        for i in range(cnt):
            out[i] = np.frombuffer(bin_data, dtype=dt, count=nc, offset=offset + i * stride)
        return out

    def nmat(node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.array(node["matrix"], dtype=float).reshape(4, 4).T
        t, r, s = np.eye(4), np.eye(4), np.eye(4)
        if "translation" in node:
            t[:3, 3] = node["translation"]
        if "rotation" in node:
            x, y, z, w = node["rotation"]
            r[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        if "scale" in node:
            s[0, 0], s[1, 1], s[2, 2] = node["scale"]
        return t @ r @ s

    tris: list[np.ndarray] = []

    def visit(nidx: int, parent: np.ndarray) -> None:
        node = gltf["nodes"][nidx]
        mat = parent @ nmat(node)
        if "mesh" in node:
            for prim in gltf["meshes"][node["mesh"]]["primitives"]:
                pos = read_acc(prim["attributes"]["POSITION"]).astype(float)
                pw = (np.hstack([pos, np.ones((len(pos), 1))]) @ mat.T)[:, :3]
                tris.append(pw[read_acc(prim["indices"]).reshape(-1, 3)] if "indices" in prim else pw.reshape(-1, 3, 3))
        for ch in node.get("children", []):
            visit(ch, mat)

    for rn in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        visit(rn, np.eye(4))
    return np.concatenate(tris, axis=0)


def export_reference_meshes() -> tuple[Path, Path]:
    y1_ref = MODELS_DIR / "y1_link6_ref_mm.stl"
    o6_ref = MODELS_DIR / "o6_hand_base_ref_mm.stl"
    if not y1_ref.exists():
        l6_mm = _read_binary_stl(Y1_LINK6_STL) * 1000.0
        rot = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        l6_aligned = l6_mm @ rot.T
        l6_aligned[:, :, 2] -= 19.0
        _write_binary_stl(y1_ref, l6_aligned)
    if not o6_ref.exists():
        _write_binary_stl(o6_ref, _read_glb_tris_m(O6_BASE_GLB) * 1000.0)
    return y1_ref, o6_ref


def _inter_vol(a, b) -> float:
    inter = a.intersect(b)
    if inter is None:
        return 0.0
    if hasattr(inter, "volume"):
        return float(inter.volume)
    return float(sum(getattr(s, "volume", 0.0) for s in inter))


def verify_geometry(piece_a, piece_b_placed, hw_items: list[tuple[str, object]], p: AdapterParams) -> dict:
    ab_inter = _inter_vol(piece_a, piece_b_placed)
    max_hw_inter, worst_hw = 0.0, ""
    for name, obj in hw_items:
        v = max(_inter_vol(obj, piece_a), _inter_vol(obj, piece_b_placed))
        if v > max_hw_inter:
            max_hw_inter, worst_hw = v, name

    nut_outer_wall = p.flange_od / 2.0 - (p.join_pcd / 2.0 + p.m3_nut_af / 2.0)
    cx, cy = p.slot_x_min + p.slot_corner_r, p.slot_y_half - p.slot_corner_r
    m3_slot_wall = math.hypot(-p.o6_hole_half_span - cx, p.o6_hole_half_span - cy) - p.slot_corner_r - p.o6_clear_d / 2.0
    va, vb = piece_a.volume / 1000.0, piece_b_placed.volume / 1000.0

    report = {
        "piece_a_valid": bool(piece_a.is_valid),
        "piece_b_valid": bool(piece_b_placed.is_valid),
        "piece_a_vol_cm3": round(va, 2),
        "piece_b_vol_cm3": round(vb, 2),
        "total_mass_pla_g": round((va + vb) * 1.24, 1),
        "total_mass_al6061_g": round((va + vb) * 2.70, 1),
        "total_stack_h_mm": round(p.total_stack_h, 2),
        "clear_cavity_h_mm": round(p.clear_cavity_h, 2),
        "ab_intersection_mm3": round(ab_inter, 6),
        "max_hw_intersection_mm3": round(max_hw_inter, 6),
        "worst_hw_pair": worst_hw or "none",
        "min_hex_nut_outer_wall_mm": round(nut_outer_wall, 3),
        "min_wall_m3_to_slot_mm": round(m3_slot_wall, 3),
    }
    print("=== OPTIMIZED V1 CAD VERIFICATION REPORT ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    assert report["piece_a_valid"] and report["piece_b_valid"], "Invalid B-Rep!"
    assert ab_inter < 1e-3, f"A/B clash: {ab_inter}"
    assert max_hw_inter < 1e-3, f"Hardware clash ({worst_hw}): {max_hw_inter}"
    assert nut_outer_wall >= 1.5, f"M3 hex nut outer wall too thin: {nut_outer_wall}"
    assert m3_slot_wall >= 0.9, f"M3-to-slot wall too thin: {m3_slot_wall}"
    return report


def _draw_top_views(axes, p: AdapterParams) -> None:
    from matplotlib.patches import Circle as MplCircle
    from matplotlib.patches import FancyBboxPatch, Polygon as MplPoly

    ax = axes[0][0]
    ax.set_title("件 A 俯视 / 底嵌 M3 螺母槽（外径 Ø57 齐平 Y1）")
    ax.set_aspect("equal"); ax.grid(True, ls="--", alpha=0.35); ax.set_xlim(-38, 38); ax.set_ylim(-42, 36)
    ax.add_patch(MplCircle((0, 0), p.flange_od / 2, fill=False, lw=2, ec="#2c3e50"))
    ax.add_patch(MplCircle((0, 0), p.plug_pocket_d / 2, fc="#ebf5fb", ec="#1f618d", lw=1.2, ls="--"))
    for deg in (45, 135, 225, 315):
        x, y = (p.y1_pcd / 2) * math.cos(math.radians(deg)), (p.y1_pcd / 2) * math.sin(math.radians(deg))
        ax.add_patch(MplCircle((x, y), p.y1_cbore_d / 2, fill=False, ec="#2980b9", lw=1.3))
        ax.add_patch(MplCircle((x, y), p.y1_clear_d / 2, fc="#d6eaf8", ec="#2980b9", lw=1.0))
    for deg in JOIN_ANGLES_DEG:
        x, y = (p.join_pcd / 2) * math.cos(math.radians(deg)), (p.join_pcd / 2) * math.sin(math.radians(deg))
        rc = p.m3_nut_af / math.sqrt(3.0)
        pts = [(x + rc * math.cos(math.radians(deg + 30 + 60 * k)), y + rc * math.sin(math.radians(deg + 30 + 60 * k))) for k in range(6)]
        ax.add_patch(MplPoly(pts, closed=True, fc="#fadbd8", ec="#c0392b", lw=1.2))
        ax.add_patch(MplCircle((x, y), p.join_clear_d / 2, fc="white", ec="#c0392b", lw=0.9))
    for deg in (0, 90, 180, 270):
        th = np.linspace(math.radians(deg - p.tab_half_angle_deg), math.radians(deg + p.tab_half_angle_deg), 20)
        ax.fill(np.concatenate([p.tab_outer_r * np.cos(th), p.tab_inner_r * np.cos(th[::-1])]), np.concatenate([p.tab_outer_r * np.sin(th), p.tab_inner_r * np.sin(th[::-1])]), fc="#a9cce3", ec="#1f618d", alpha=0.7)
    ax.text(-36, -40, "蓝：4×M4 沉头孔 Ø8×5（PCD Ø38）｜红：±18°/±108° M3 螺母槽 S5.8\n中心虚线：Ø24 盲槽（3 mm 绝缘底）｜底止口 Ø29.6×3", fontsize=7.2)

    ax = axes[0][1]
    ax.set_title("件 B 俯视图（顶部收锥 Ø37 贴合 O6）")
    ax.set_aspect("equal"); ax.grid(True, ls="--", alpha=0.35); ax.set_xlim(-38, 38); ax.set_ylim(-42, 36)
    ax.add_patch(MplCircle((0, 0), p.flange_od / 2, fill=False, lw=1.4, ls="--", ec="#7f8c8d"))
    ax.add_patch(MplCircle((0, 0), p.barrel_od / 2, fill=False, lw=1.5, ls=":", ec="#d35400"))
    ax.add_patch(MplCircle((0, 0), p.crown_top_od / 2, fill=False, lw=2, ec="#d35400"))
    for deg in JOIN_ANGLES_DEG:
        x, y = (p.join_pcd / 2) * math.cos(math.radians(deg)), (p.join_pcd / 2) * math.sin(math.radians(deg))
        ax.add_patch(MplCircle((x, y), 2.75, fill=False, ec="#7f8c8d", ls=":", lw=1.0))
        ax.add_patch(MplCircle((x, y), p.join_clear_d / 2, fc="#fdebd0", ec="#d35400", lw=1.2))
    for sx in (-p.o6_hole_half_span, p.o6_hole_half_span):
        for sy in (-p.o6_hole_half_span, p.o6_hole_half_span):
            ax.add_patch(MplCircle((sx, sy), p.o6_boss_pocket_d / 2, fill=False, ec="#27ae60", lw=1.1, ls="--"))
            ax.add_patch(MplCircle((sx, sy), p.o6_clear_d / 2, fc="#d4efdf", ec="#27ae60", lw=1.2))
    slot_w = p.slot_x_max - p.slot_x_min
    ax.add_patch(FancyBboxPatch((p.slot_x_min + p.slot_corner_r, -p.slot_y_half + p.slot_corner_r), slot_w - 2 * p.slot_corner_r, 2 * p.slot_y_half - 2 * p.slot_corner_r, boxstyle=f"round,pad={p.slot_corner_r}", fc="#fadbd8", ec="#c0392b", lw=1.4))
    ax.annotate("出线窗（无螺钉）\n宽 22 mm", xy=(-20.3, 0), xytext=(-37, 17), arrowprops=dict(arrowstyle="->", color="#c0392b"), fontsize=7.5, color="#c0392b")
    ax.text(-36, -40, "绿：4×M3 Ø3.4（20×20），避让窝 Ø5.4×2.2\n-X 出线口正下方无螺钉，线缆贴合顺滑", fontsize=7.2)


def render_blueprint(p: AdapterParams, out_path: Path) -> None:
    """绘制四视图全中文尺寸工程图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Polygon as MplPoly, Rectangle

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), dpi=140)
    fig.suptitle("Y1 — O6 右手 转接件优化版（Ø57 齐平 + 窗下无螺钉 + 总高 46 mm）", fontsize=13.5, fontweight="bold")
    _draw_top_views(axes, p)

    # 3. X-Z 剖视图
    ax = axes[1][0]
    ax.set_title("X-Z 剖视图（Y=0）：总高 46 mm / 净腔 37 mm")
    ax.set_aspect("equal"); ax.grid(True, ls="--", alpha=0.35); ax.set_xlim(-44, 42); ax.set_ylim(-8, 56)
    ax.add_patch(MplPoly([(-28.5, 0), (-14.8, 0), (-14.8, -3), (-12, -3), (-12, 3), (12, 3), (12, -3), (14.8, -3), (14.8, 0), (28.5, 0), (28.5, 10), (12, 10), (12, 3), (-12, 3), (-12, 10), (-28.5, 10)], closed=True, fc="#85c1e9", ec="#1f618d", lw=1.2, label="件 A（Ø57 齐平 Y1 + 3 mm 绝缘底）"))
    ax.add_patch(MplPoly([(-28.5, 10), (-17.4, 10), (-17.4, 17.5), (-20.3, 17.5), (-20.3, 16.5), (-28.5, 16.5)], closed=True, fc="#f5b041", ec="#a04000", lw=1.2, label="件 B（顶部收锥 Ø40.6→Ø37）"))
    ax.add_patch(MplPoly([(-20.3, 39), (-17.4, 39), (-17.4, 40), (-8.5, 40), (-8.5, 46), (-18.5, 46), (-20.3, 42)], closed=True, fc="#f5b041", ec="#a04000", lw=1.2))
    ax.add_patch(MplPoly([(17.4, 10), (28.5, 10), (28.5, 16.5), (20.3, 16.5), (20.3, 42), (18.5, 46), (4.0, 46), (4.0, 40), (17.4, 40)], closed=True, fc="#f5b041", ec="#a04000", lw=1.2))
    ax.add_patch(Rectangle((-8.5, 24), 7.8, 22, fc="#e74c3c", ec="#922b21", alpha=0.78, lw=1.2, label="XT30(2+2) 插头（约 22 mm）"))
    t = np.linspace(0, math.pi / 2, 30)
    ax.plot(-5.9 - 14.0 * np.sin(t), 24.0 - 2.0 * (1 - np.cos(t)), color="#922b21", lw=3.8)
    ax.plot([-19.9, -39], [22.0, 22.0], color="#922b21", lw=3.8, label="无阻挡自然出线")
    ax.annotate("", xy=(31.5, 3), xytext=(31.5, 40), arrowprops=dict(arrowstyle="<->", color="k"))
    ax.text(32.5, 21.5, "内腔\n37 mm", fontsize=7.6, va="center")
    ax.axhline(46, color="#27ae60", lw=1.0, ls="--")
    ax.text(0, 48.5, "O6 底座安装面（Z=46.0 mm）", ha="center", fontsize=8, color="#1e8449")
    ax.legend(fontsize=7.1, loc="lower right")

    # 4. -X 侧视图
    ax = axes[1][1]
    ax.set_title("-X 侧视图（22 × 21.5 mm R5 窗口，下方无螺钉）")
    ax.set_aspect("equal"); ax.grid(True, ls="--", alpha=0.35); ax.set_xlim(-36, 36); ax.set_ylim(-8, 54)
    ax.add_patch(Rectangle((-28.5, 0), 57, 10, fc="#85c1e9", ec="#1f618d", lw=1.2))
    ax.add_patch(Rectangle((-14.8, -3), 29.6, 3, fc="#85c1e9", ec="#1f618d", lw=1.2))
    ax.add_patch(Rectangle((-28.5, 10), 57, 6.5, fc="#f5b041", ec="#a04000", lw=1.2))
    ax.add_patch(MplPoly([(-20.3, 16.5), (20.3, 16.5), (20.3, 42), (18.5, 46), (-18.5, 46), (-20.3, 42)], closed=True, fc="#f5b041", ec="#a04000", lw=1.2))
    ax.add_patch(FancyBboxPatch((-p.window_width / 2 + p.window_corner_r, 10 + p.window_z_min + p.window_corner_r), p.window_width - 2 * p.window_corner_r, (p.window_z_max - p.window_z_min) - 2 * p.window_corner_r, boxstyle=f"round,pad={p.window_corner_r}", fc="white", ec="#c0392b", lw=1.8))
    ax.text(0, 28.2, "22 × 21.5 mm\nR5 圆角窗口\n（下方无螺钉）", ha="center", va="center", fontsize=8, color="#c0392b")
    ax.text(-33, -6, "总高 46.0 mm（较初版缩短 10 mm，外径齐平 Ø57.0 mm）", fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def render_mujoco_assembly(p: AdapterParams, pa_stl: Path, pb_stl: Path, y1_ref: Path, o6_ref: Path, out_path: Path) -> None:
    """Render 2-panel 3D verification view matching user's screenshot framing."""
    import mujoco
    from PIL import Image

    o6_z_m = (p.total_stack_h - 2.0) * 0.001
    xml = f"""
<mujoco model="adapter_opt_preview">
  <compiler angle="radian"/>
  <asset>
    <mesh name="y1_link6" file="{y1_ref.as_posix()}" scale="0.001 0.001 0.001"/>
    <mesh name="piece_a" file="{pa_stl.as_posix()}" scale="0.001 0.001 0.001"/>
    <mesh name="piece_b" file="{pb_stl.as_posix()}" scale="0.001 0.001 0.001"/>
    <mesh name="o6_base" file="{o6_ref.as_posix()}" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <light pos="0.25 -0.25 0.30" dir="-0.6 0.6 -0.5" diffuse="0.9 0.9 0.9"/>
    <light pos="-0.25 0.20 0.25" dir="0.6 -0.5 -0.5" diffuse="0.6 0.6 0.6"/>
    <light pos="-0.25 -0.05 0.04" dir="1 0.1 0" diffuse="0.55 0.55 0.55"/>
    <geom type="mesh" mesh="y1_link6" rgba="0.82 0.85 0.88 1"/>
    <geom type="mesh" mesh="piece_a" rgba="0.25 0.48 0.72 1"/>
    <geom type="mesh" mesh="piece_b" pos="0 0 {p.piece_a_thickness * 0.001:.6f}" rgba="0.90 0.56 0.19 1"/>
    <geom type="mesh" mesh="o6_base" pos="0 0 {o6_z_m:.6f}" rgba="0.22 0.24 0.28 0.92"/>
    <geom type="box" pos="-0.0059 0 0.035" size="0.0039 0.0075 0.011" rgba="0.85 0.18 0.15 1"/>
    <geom type="capsule" fromto="-0.0059 0 0.024 -0.016 0 0.022" size="0.0032" rgba="0.78 0.12 0.12 1"/>
    <geom type="capsule" fromto="-0.016 0 0.022 -0.038 0 0.022" size="0.0032" rgba="0.78 0.12 0.12 1"/>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=480, width=640)

    cam1 = mujoco.MjvCamera(); cam1.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam1.lookat[:] = [0.0, 0.0, 0.044]; cam1.distance = 0.21; cam1.azimuth = -35.0; cam1.elevation = -14.0
    renderer.update_scene(data, camera=cam1); img1 = renderer.render().copy()

    cam2 = mujoco.MjvCamera(); cam2.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam2.lookat[:] = [-0.004, 0.0, 0.029]; cam2.distance = 0.115; cam2.azimuth = 0.0; cam2.elevation = -4.0
    renderer.update_scene(data, camera=cam2); img2 = renderer.render().copy()
    renderer.close()

    canvas = Image.new("RGB", (1280, 480))
    canvas.paste(Image.fromarray(img1), (0, 0))
    canvas.paste(Image.fromarray(img2), (640, 0))
    canvas.save(out_path)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    p = AdapterParams()
    piece_a = build_piece_a(p)
    piece_b = build_piece_b(p)
    piece_b_placed = piece_b.moved(Locations((0.0, 0.0, p.piece_a_thickness)).locations[0])
    hw_comp, hw_items = build_hardware_envelopes(p)
    verify_geometry(piece_a, piece_b_placed, hw_items, p)

    pa_step, pa_stl = MODELS_DIR / "y1_base_flange.step", MODELS_DIR / "y1_base_flange.stl"
    pb_step, pb_stl = MODELS_DIR / "o6_riser_mount.step", MODELS_DIR / "o6_riser_mount.stl"
    asm_step = MODELS_DIR / "y1_o6_adapter_assembly.step"
    export_step(piece_a, pa_step); export_stl(piece_a, pa_stl, tolerance=0.02, angular_tolerance=0.1)
    export_step(piece_b, pb_step); export_stl(piece_b, pb_stl, tolerance=0.02, angular_tolerance=0.1)
    piece_a.label, piece_b_placed.label = "y1_base_flange", "o6_riser_mount"
    export_step(Compound(label="y1_o6_adapter_assembly", children=[piece_a, piece_b_placed, hw_comp]), asm_step)

    y1_ref, o6_ref = export_reference_meshes()
    bp_png, rnd_png = DOCS_DIR / "adapter_blueprint.png", DOCS_DIR / "adapter_assembly_render.png"
    render_blueprint(p, bp_png)
    render_mujoco_assembly(p, pa_stl, pb_stl, y1_ref, o6_ref, rnd_png)
    print("\n=== EXPORTED FILES ===")
    for f in [pa_step, pa_stl, pb_step, pb_stl, asm_step, y1_ref, o6_ref, bp_png, rnd_png]:
        print(f"  {f.name:32s} {f.stat().st_size:>10,} bytes")


if __name__ == "__main__":
    main()
