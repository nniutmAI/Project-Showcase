"""Read-only natural-language motion target preview for Y1 6-axis joint inputs.

Converts natural-language instructions (visual target + approach offset, direct
joint angles/deltas, or relative Cartesian adjustments) into validated 6-axis
joint targets without ever sending hardware commands.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

from Verification.robot_sdk.runtime.policy import SDK_LIMITS, numbers, validate_target
from Verification.robot_sdk.runtime.pose_motion import rotation
from Verification.robot_sdk.runtime.pose_preflight import cross, matrix, orientation_error, solve as linear_solve
from Verification.services import assistant_models
from Verification.services.button_localization import locate
from Verification.services.handeye_calibration import HandEyeCalibration
from Verification.services.model_client import ModelClient, ModelRequestError
from Verification.services.y1_preflight import check_input, kinematics

TEXT_MOTION_PROMPT = '''你是 Y1 六轴机械臂运动指令解析器，只将用户自然语言解析为结构化 JSON，不执行任何控制。
机械臂共 6 个旋转关节 J1～J6（单位：度），基座末端坐标 X(前+)/Y(左+)/Z(上+)（单位：mm）。
请根据用户指令只返回以下四种 JSON 之一：
1. 指定全部或部分关节绝对角度：{"kind":"joint_abs","joints":{"1":角度,"2":角度}}（未提及的关节保持当前值；若说“归零/回零位”，返回 1～6 全 0）
2. 关节相对微调：{"kind":"joint_rel","deltas":{"1":变化度数}}（正转/增加/加为正，反转/减少/减为负）
3. 末端相对平移（不看相机画面，仅按方向移动末端）：{"kind":"pose_rel_mm","delta_xyz_mm":[dx,dy,dz]}（前+X 后-X，左+Y 右-Y，上+Z 下-Z，单位 mm；1 cm = 10 mm）
4. 需要结合相机画面中的目标（按钮、旋钮、屏幕、物体等）定位：{"kind":"visual_target"}
无法理解时返回 {"kind":"unknown","reason":"简短原因"}。严禁编造数值。'''

_CN_AXIS = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '两': 2}
_VISUAL_HINT = re.compile(
    r'(?:按[钮扭键]|旋[钮纽]|开[关關]|[屏频平]幕|显示器|示波器|通道|接口|插孔|探头|红|黄|绿|蓝|白|黑|'
    r'左上|右上|左下|右下|中间|中心|画面|图中|标点|这里|这个|那个|RUN|STOP|AUTO|OK|MENU|POWER|电源|确定|取消)',
    re.IGNORECASE,
)
_MOTION_TYPOS = (
    ('按扭', '按钮'), ('旋纽', '旋钮'), ('频幕', '屏幕'), ('平幕', '屏幕'),
    ('角渡', '角度'), ('公分', 'cm'), ('厘米', 'cm'), ('毫米', 'mm'), ('公厘', 'mm'),
)


def _clean_text(question: str) -> str:
    text = (question or '').strip()
    for wrong, right in _MOTION_TYPOS:
        text = text.replace(wrong, right)
    return text


def _to_mm(val: str, unit: str) -> float:
    num = float(val)
    u = (unit or 'mm').lower()
    if u in ('cm',):
        return num * 10.0
    if u in ('m', '米'):
        return num * 1000.0
    return num


def parse_visual_offset_mm(question: str) -> tuple[list[float], str]:
    """Extract camera-frame [dx, dy, dz] offset (mm) from natural phrasing.

    Camera optical frame: X right (+), Y down (+), Z forward toward target (+).
    '前方 5 cm' means stopping 50 mm in front of the target toward the camera (dz = -50).
    """
    text = _clean_text(question)
    dx = dy = dz = 0.0
    labels: list[str] = []
    patterns = (
        (r'(?:正?前[方边面头]?|外侧|退后|留出|停在[^0-9]{0,6}?前)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (0, 0, -1), '前方'),
        (r'(?:后[方边面]|往里|深入|按下|压下)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (0, 0, 1), '深入'),
        (r'(?:正?上[方边面]|往上|抬高|高于)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (0, -1, 0), '上方'),
        (r'(?:正?下[方边面]|往下|低于)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (0, 1, 0), '下方'),
        (r'(?:左[侧边面方]?|往左|偏左)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (-1, 0, 0), '左侧'),
        (r'(?:右[侧边面方]?|往右|偏右)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (1, 0, 0), '右侧'),
    )
    for pat, (sx, sy, sz), name in patterns:
        for match in re.finditer(pat, text, flags=re.IGNORECASE):
            mm = _to_mm(match.group(1), match.group(2) or 'mm')
            dx += sx * mm
            dy += sy * mm
            dz += sz * mm
            labels.append(f'{name} {mm:g} mm')
    return [dx, dy, dz], '、'.join(labels)


def _rotate_display_offset_mm(offset_mm: list[float], rotation: int) -> list[float]:
    """Map display-space [dx, dy, dz] offset into native camera optical frame."""
    dx, dy, dz = offset_mm
    if rotation == 90:
        return [dy, -dx, dz]
    if rotation == 180:
        return [-dx, -dy, dz]
    if rotation == 270:
        return [-dy, dx, dz]
    return [dx, dy, dz]


def _valid_capture_pose(context: dict | None, fallback_pose: list[float]) -> list[float]:
    raw = (context or {}).get('capture_pose') if isinstance(context, dict) else None
    if (
        isinstance(raw, (list, tuple))
        and len(raw) >= 6
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in raw[:6])
    ):
        return [float(v) for v in raw[:6]]
    return fallback_pose


def _require_ready_joints(state: dict) -> tuple[list[float], list[tuple[float, float]]]:
    if not isinstance(state, dict) or not state.get('connected') or not state.get('fresh'):
        raise ValueError('机械臂尚未连接或反馈已过期，请先点击上方“连接并读取”获取实时关节状态')
    raw = (state.get('sample') or {}).get('position') or []
    current = numbers(raw[:6], 6)
    limits = state.get('limits_rad') or SDK_LIMITS
    return current, limits


DEFAULT_TCP_OFFSET_MM = (168.0, 0.0, 0.0)
DEFAULT_VISUAL_STANDOFF_MM = 60.0
MAX_TIP_BIAS_MM = 60.0
MAX_RIGID_ROTATION_DEG = 20.0
MAX_RIGID_RMS_MM = 15.0
MIN_TRIANGLE_SPAN_MM = 15.0


def _tip_bias_path(handeye) -> Path | None:
    root = getattr(handeye, 'root', None)
    if isinstance(root, (str, os.PathLike)):
        return Path(root) / 'tip_bias.json'
    return None


def _valid_vec3(values, *, max_abs: float | None = None) -> list[float] | None:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        return None
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None
        fv = float(v)
        if max_abs is not None and abs(fv) > max_abs:
            return None
        out.append(round(fv, 2))
    return out


def _valid_rot3x3(mat) -> list[list[float]] | None:
    if not isinstance(mat, (list, tuple)) or len(mat) != 3:
        return None
    rows: list[list[float]] = []
    for row in mat:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            return None
        vals: list[float] = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                return None
            vals.append(float(v))
        rows.append(vals)
    import numpy as np
    arr = np.asarray(rows, dtype=float)
    if float(np.max(np.abs(arr @ arr.T - np.eye(3)))) > 1e-2:
        return None
    if float(np.linalg.det(arr)) < 0.9:
        return None
    return [[round(v, 7) for v in r] for r in rows]


def _valid_pairs(raw_pairs) -> list[dict]:
    if not isinstance(raw_pairs, list):
        return []
    out: list[dict] = []
    for item in raw_pairs:
        if not isinstance(item, dict):
            continue
        r = _valid_vec3(item.get('raw_mm'))
        a = _valid_vec3(item.get('actual_mm'))
        if r is None or a is None:
            continue
        out.append({
            'label': str(item.get('label') or '点位').strip()[:40] or '点位',
            'raw_mm': r,
            'actual_mm': a,
            'delta_mm': [round(a[i] - r[i], 2) for i in range(3)],
            'recorded_at': item.get('recorded_at'),
        })
    return out


def _solve_rigid_kabsch(pairs: list[dict]) -> tuple[list[list[float]], list[float], float, float] | None:
    """Solve proper 3D rigid transform (R, t) minimizing ||(R @ raw + t) - actual|| via Kabsch SVD.

    Returns None when points are too few (<3) or nearly collinear; raises ValueError if rotation
    or residual RMS exceeds safety bounds.
    """
    if len(pairs) < 3:
        return None
    import numpy as np
    raw = np.asarray([p['raw_mm'] for p in pairs], dtype=float)
    act = np.asarray([p['actual_mm'] for p in pairs], dtype=float)
    mu_r = raw.mean(axis=0)
    mu_a = act.mean(axis=0)
    x = raw - mu_r
    y = act - mu_a
    _, sx, _ = np.linalg.svd(x, full_matrices=False)
    if len(sx) < 2 or float(sx[1]) < MIN_TRIANGLE_SPAN_MM:
        return None
    u, _, vt = np.linalg.svd(x.T @ y)
    r_mat = vt.T @ u.T
    if float(np.linalg.det(r_mat)) < 0.0:
        vt[-1, :] *= -1.0
        r_mat = vt.T @ u.T
    t_vec = mu_a - (r_mat @ mu_r)
    cos_ang = max(-1.0, min(1.0, (float(np.trace(r_mat)) - 1.0) / 2.0))
    rot_deg = round(math.degrees(math.acos(cos_ang)), 2)
    pred = (raw @ r_mat.T) + t_vec
    rms_mm = round(float(np.sqrt(np.mean(np.sum((pred - act) ** 2, axis=1)))), 2)
    if rot_deg > MAX_RIGID_ROTATION_DEG:
        raise ValueError(
            f'多点配准旋转角过大（{rot_deg:.1f}° > {MAX_RIGID_ROTATION_DEG:g}°），'
            '请检查是否存在配错按键或相机松动，建议删除异常点位后重采'
        )
    if rms_mm > MAX_RIGID_RMS_MM:
        raise ValueError(
            f'多点配准残差过大（RMS {rms_mm:.1f} mm > {MAX_RIGID_RMS_MM:g} mm），'
            '请检查各点位指尖是否准确对准后重采'
        )
    return (
        [[round(float(v), 7) for v in row] for row in r_mat],
        [round(float(v), 2) for v in t_vec],
        rms_mm,
        rot_deg,
    )


def apply_tip_calibration(xyz_mm: list[float], cal: dict | None) -> list[float]:
    """Apply saved 3D rigid transform (preferred) or constant base translation bias."""
    if not isinstance(cal, dict):
        return [round(float(v), 2) for v in xyz_mm[:3]]
    r_mat = _valid_rot3x3(cal.get('rotation_matrix'))
    t_vec = _valid_vec3(cal.get('translation_mm'))
    if r_mat is not None and t_vec is not None:
        p = [float(v) for v in xyz_mm[:3]]
        return [
            round(r_mat[i][0] * p[0] + r_mat[i][1] * p[1] + r_mat[i][2] * p[2] + t_vec[i], 2)
            for i in range(3)
        ]
    bias = _valid_vec3(cal.get('base_bias_mm'), max_abs=MAX_TIP_BIAS_MM) or [0.0, 0.0, 0.0]
    return [round(float(xyz_mm[i]) + bias[i], 2) for i in range(3)]


def load_tip_bias(handeye=None) -> dict:
    """Load persisted base-frame tip bias / 3D rigid workspace calibration from handeye dir."""
    default = {
        'base_bias_mm': [0.0, 0.0, 0.0],
        'rotation_matrix': None,
        'translation_mm': None,
        'pairs': [],
        'rms_error_mm': None,
        'rotation_deg': None,
        'mode': 'none',
        'tcp_offset_mm': None,
        'updated_at': None,
        'note': '',
    }
    path = _tip_bias_path(handeye)
    if path is None or not path.is_file():
        return default
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return default
    if not isinstance(raw, dict):
        return default
    bias = _valid_vec3(raw.get('base_bias_mm'), max_abs=MAX_TIP_BIAS_MM) or [0.0, 0.0, 0.0]
    tcp = _valid_vec3(raw.get('tcp_offset_mm'))
    r_mat = _valid_rot3x3(raw.get('rotation_matrix'))
    t_vec = _valid_vec3(raw.get('translation_mm'))
    pairs = _valid_pairs(raw.get('pairs'))
    has_rigid = r_mat is not None and t_vec is not None and len(pairs) >= 3
    has_bias = any(abs(v) >= 0.01 for v in bias)
    mode = 'rigid_3d' if has_rigid else ('translation' if has_bias else 'none')
    rms = raw.get('rms_error_mm')
    rot_deg = raw.get('rotation_deg')
    return {
        'base_bias_mm': bias,
        'rotation_matrix': r_mat if has_rigid else None,
        'translation_mm': t_vec if has_rigid else None,
        'pairs': pairs,
        'rms_error_mm': round(float(rms), 2) if has_rigid and isinstance(rms, (int, float)) else None,
        'rotation_deg': round(float(rot_deg), 2) if has_rigid and isinstance(rot_deg, (int, float)) else None,
        'mode': mode,
        'tcp_offset_mm': tcp,
        'updated_at': raw.get('updated_at'),
        'note': str(raw.get('note') or '')[:200],
    }


def _write_tip_bias_file(path: Path, payload: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)
    return payload


def save_tip_bias(handeye, base_bias_mm, tcp_offset_mm=None, note: str = '') -> dict:
    """Validate and atomically save constant base-frame tip bias (clears multi-point rigid model)."""
    path = _tip_bias_path(handeye)
    if path is None:
        raise ValueError('当前环境未配置手眼标定存储目录，无法保存偏差校准')
    bias = _valid_vec3(base_bias_mm)
    if bias is None:
        raise ValueError('偏差补偿必须是 3 个有效数字 [dx, dy, dz]（mm）')
    if any(abs(v) > MAX_TIP_BIAS_MM for v in bias):
        raise ValueError(f'单轴偏差补偿超出安全上限 ±{MAX_TIP_BIAS_MM:g} mm，请核对目标像素或重做手眼标定')
    tcp = None
    if tcp_offset_mm is not None:
        tcp = _valid_vec3(tcp_offset_mm)
        if tcp is None:
            raise ValueError('工具指尖偏置必须是 3 个有效数字 [x, y, z]（mm）')
    has_bias = any(abs(v) >= 0.01 for v in bias)
    payload = {
        'base_bias_mm': bias,
        'rotation_matrix': None,
        'translation_mm': None,
        'pairs': [],
        'rms_error_mm': None,
        'rotation_deg': None,
        'mode': 'translation' if has_bias else 'none',
        'tcp_offset_mm': tcp,
        'updated_at': round(time.time(), 3),
        'note': str(note or '')[:200],
    }
    return _write_tip_bias_file(path, payload)


def _save_pairs_calibration(handeye, pairs: list[dict], tcp_offset_mm=None, note: str = '') -> dict:
    path = _tip_bias_path(handeye)
    if path is None:
        raise ValueError('当前环境未配置手眼标定存储目录，无法保存偏差校准')
    if not pairs:
        return save_tip_bias(handeye, [0.0, 0.0, 0.0], tcp_offset_mm=tcp_offset_mm, note=note or '已清空标定点位')
    mean_bias = [
        round(sum(p['actual_mm'][i] - p['raw_mm'][i] for p in pairs) / len(pairs), 2)
        for i in range(3)
    ]
    if any(abs(v) > MAX_TIP_BIAS_MM for v in mean_bias):
        raise ValueError(f'平均偏差 {mean_bias} mm 超出安全上限 ±{MAX_TIP_BIAS_MM:g} mm')
    solved = _solve_rigid_kabsch(pairs) if len(pairs) >= 3 else None
    if solved is not None:
        r_mat, t_vec, rms_mm, rot_deg = solved
        mode = 'rigid_3d'
        auto_note = note or f'3D 刚体配准（{len(pairs)} 点，RMS {rms_mm} mm，修正角 {rot_deg}°）'
    else:
        r_mat = t_vec = rms_mm = rot_deg = None
        mode = 'translation' if any(abs(v) >= 0.01 for v in mean_bias) else 'none'
        if len(pairs) >= 3:
            auto_note = note or f'已采 {len(pairs)} 点（点位接近共线，请再补采 1 个不同位置的按键以启用 3D 旋转+平移）'
        else:
            auto_note = note or f'已采 {len(pairs)}/3 点（当前按平均平移补偿，再采 {3 - len(pairs)} 个不共线按键将自动升级为 3D 刚体配准）'
    payload = {
        'base_bias_mm': mean_bias,
        'rotation_matrix': r_mat,
        'translation_mm': t_vec,
        'pairs': pairs,
        'rms_error_mm': rms_mm,
        'rotation_deg': rot_deg,
        'mode': mode,
        'tcp_offset_mm': tcp_offset_mm,
        'updated_at': round(time.time(), 3),
        'note': str(auto_note)[:200],
    }
    return _write_tip_bias_file(path, payload)


def add_calibration_pair(
    handeye,
    state: dict,
    raw_robot_xyz_mm,
    label: str = '',
    payload: dict | None = None,
) -> dict:
    """Record a (raw visual prediction -> live fingertip FK) pair and auto-solve 3D rigid transform when >=3 points."""
    current, _ = _require_ready_joints(state)
    raw = _valid_vec3(raw_robot_xyz_mm)
    if raw is None:
        raise ValueError('缺少未补偿前的视觉预测基座坐标 raw_robot_xyz_mm')
    tcp_mm = tcp_offset_mm(payload, handeye)
    fk_p, fk_r, _, _ = kinematics().forward(current)
    actual_tip_mm = [round(v * 1000.0, 2) for v in _tcp_point(fk_p, fk_r, [v / 1000.0 for v in tcp_mm])]
    delta = [round(actual_tip_mm[i] - raw[i], 2) for i in range(3)]
    if any(abs(v) > MAX_TIP_BIAS_MM for v in delta):
        raise ValueError(
            f'实机指尖与视觉预测差值 {delta} mm 过大（超过 ±{MAX_TIP_BIAS_MM:g} mm），'
            '请先核对是否选对了同一按钮或重做手眼标定'
        )
    existing = load_tip_bias(handeye)
    pairs = list(existing.get('pairs') or [])
    clean_label = str(label or '').strip()[:40] or f'点位 {len(pairs) + 1}'
    new_entry = {
        'label': clean_label,
        'raw_mm': raw,
        'actual_mm': actual_tip_mm,
        'delta_mm': delta,
        'recorded_at': round(time.time(), 3),
    }
    replaced = False
    for idx, item in enumerate(pairs):
        same_name = item['label'].lower() == clean_label.lower()
        near_raw = math.dist(item['raw_mm'], raw) < 15.0
        if same_name or near_raw:
            pairs[idx] = new_entry
            replaced = True
            break
    if not replaced:
        pairs.append(new_entry)
        if len(pairs) > 8:
            pairs = pairs[-8:]
    saved = _save_pairs_calibration(handeye, pairs, tcp_offset_mm=existing.get('tcp_offset_mm'))
    return {
        **saved,
        'actual_tip_xyz_mm': actual_tip_mm,
        'raw_robot_xyz_mm': raw,
    }


def remove_calibration_pair(handeye, label: str | None = None, index: int | None = None) -> dict:
    """Remove a recorded calibration pair by label or index and re-solve remaining pairs."""
    existing = load_tip_bias(handeye)
    pairs = list(existing.get('pairs') or [])
    if index is not None and isinstance(index, int) and 0 <= index < len(pairs):
        pairs.pop(index)
    elif label:
        target = str(label).strip().lower()
        pairs = [p for p in pairs if p['label'].lower() != target]
    return _save_pairs_calibration(handeye, pairs, tcp_offset_mm=existing.get('tcp_offset_mm'))


def calibrate_tip_bias_from_actual(handeye, state: dict, raw_robot_xyz_mm, payload: dict | None = None, note: str = '') -> dict:
    """Compute and save base-frame bias between live fingertip FK and uncompensated visual prediction."""
    current, _ = _require_ready_joints(state)
    raw = _valid_vec3(raw_robot_xyz_mm)
    if raw is None:
        raise ValueError('缺少未补偿前的视觉预测基座坐标 raw_robot_xyz_mm')
    tcp_mm = tcp_offset_mm(payload, handeye)
    fk_p, fk_r, _, _ = kinematics().forward(current)
    actual_tip_mm = [v * 1000.0 for v in _tcp_point(fk_p, fk_r, [v / 1000.0 for v in tcp_mm])]
    bias = [round(actual_tip_mm[i] - raw[i], 2) for i in range(3)]
    if any(abs(v) > MAX_TIP_BIAS_MM for v in bias):
        raise ValueError(
            f'实机指尖与视觉预测差值 {bias} mm 过大（超过 ±{MAX_TIP_BIAS_MM:g} mm），'
            '请先核对是否选对了同一按钮或重做手眼标定'
        )
    saved = save_tip_bias(handeye, bias, note=note or '实机指尖对齐标定')
    return {
        **saved,
        'actual_tip_xyz_mm': [round(v, 2) for v in actual_tip_mm],
        'raw_robot_xyz_mm': raw,
    }


def tcp_offset_mm(payload: dict | None = None, handeye=None) -> list[float]:
    """Tool-tip offset [x, y, z] mm in link6 frame.

    167.3 mm comes from official Y1 CAD (y1_with_gripper.urdf + link7.STL/link8.STL)
    plus ~1 mm tape at the closed fingertip, corroborated by RealSense hand-eye
    sample_01.png fingertip ray intersection.
    """
    raw = (payload or {}).get('tcp_offset_mm') if isinstance(payload, dict) else None
    if isinstance(raw, (list, tuple)) and len(raw) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in raw):
        return [float(v) for v in raw]
    env_val = (os.environ.get('Y1_TCP_OFFSET_MM') or '').strip()
    if env_val:
        parts = [p.strip() for p in env_val.split(',') if p.strip()]
        try:
            nums = [float(p) for p in parts]
            if len(nums) == 1 and math.isfinite(nums[0]):
                return [nums[0], 0.0, 0.0]
            if len(nums) == 3 and all(math.isfinite(v) for v in nums):
                return nums
        except ValueError:
            pass
    saved_tcp = load_tip_bias(handeye).get('tcp_offset_mm')
    if isinstance(saved_tcp, list) and len(saved_tcp) == 3:
        return [float(v) for v in saved_tcp]
    return list(DEFAULT_TCP_OFFSET_MM)


def _tip_to_flange_xyz_mm(tip_xyz_mm: list[float], pose: list[float], tcp_mm: list[float]) -> list[float]:
    r = rotation(pose)
    ox = r[0] * tcp_mm[0] + r[1] * tcp_mm[1] + r[2] * tcp_mm[2]
    oy = r[3] * tcp_mm[0] + r[4] * tcp_mm[1] + r[5] * tcp_mm[2]
    oz = r[6] * tcp_mm[0] + r[7] * tcp_mm[1] + r[8] * tcp_mm[2]
    return [round(float(tip_xyz_mm[0]) - ox, 2), round(float(tip_xyz_mm[1]) - oy, 2), round(float(tip_xyz_mm[2]) - oz, 2)]


def _parse_direct_joints_deg(text: str, current_deg: list[float]) -> tuple[list[float], str] | None:
    if re.search(r'(?:全部|六轴|关节|机械臂)?\s*(?:归零|回零位?|回到零位)', text):
        return [0.0] * 6, '六轴归零目标'
    tuple_match = re.search(
        r'(?:六轴|关节|角度|目标)[^-\d]{0,10}(-?\d+(?:\.\d+)?(?:\s*[,，、/ ]\s*-?\d+(?:\.\d+)?){5})',
        text,
    )
    if tuple_match:
        vals = [float(v) for v in re.split(r'[\s,，、/]+', tuple_match.group(1).strip()) if v]
        if len(vals) == 6:
            return vals, '指定六轴目标角度'
    target = list(current_deg)
    changed: list[str] = []
    joint_pat = re.compile(
        r'(?:[jJ]\s*([1-6])|第?\s*([1-6一二三四五六两])\s*(?:轴|关节))\s*'
        r'(?:(加|增加|正转|往上|往正|\+)|(减|减少|反转|回退|往下|往负|-)|(转到|设为|设置到?|调到|移动到|移到|=|为))?\s*'
        r'([+-]?\d+(?:\.\d+)?)\s*(?:度|°|deg)?'
    )
    for m in joint_pat.finditer(text):
        g2 = m.group(2)
        idx = int(m.group(1)) if m.group(1) else (_CN_AXIS[g2] if g2 in _CN_AXIS else int(g2))
        val = float(m.group(6))
        if m.group(3):
            target[idx - 1] = round(target[idx - 1] + abs(val), 3)
            changed.append(f'J{idx}{val:+.2f}°')
        elif m.group(4):
            target[idx - 1] = round(target[idx - 1] - abs(val), 3)
            changed.append(f'J{idx}{-abs(val):+.2f}°')
        else:
            target[idx - 1] = round(val, 3)
            changed.append(f'J{idx}→{val:.2f}°')
    if changed:
        return target, '关节目标（' + '，'.join(changed) + '）'
    return None


def _parse_relative_pose_mm(text: str) -> tuple[list[float], str] | None:
    if _VISUAL_HINT.search(text):
        return None
    dx = dy = dz = 0.0
    parts: list[str] = []
    axis_rules = (
        (r'(?:[xX]\s*(?:轴)?\s*(?:加|增加|\+)|(?:末端|机械臂)?\s*(?:往|向)?前[移探进伸推]?)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (1, 0, 0), '前移'),
        (r'(?:[xX]\s*(?:轴)?\s*(?:减|减少|-)|(?:末端|机械臂)?\s*(?:往|向)?后[移退缩拉]?)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (-1, 0, 0), '后退'),
        (r'(?:[yY]\s*(?:轴)?\s*(?:加|增加|\+)|(?:末端|机械臂)?\s*(?:往|向)?左[移偏]?)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (0, 1, 0), '左移'),
        (r'(?:[yY]\s*(?:轴)?\s*(?:减|减少|-)|(?:末端|机械臂)?\s*(?:往|向)?右[移偏]?)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (0, -1, 0), '右移'),
        (r'(?:[zZ]\s*(?:轴)?\s*(?:加|增加|\+)|(?:末端|机械臂)?\s*(?:往|向)?上[移抬升提]?)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (0, 0, 1), '上抬'),
        (r'(?:[zZ]\s*(?:轴)?\s*(?:减|减少|-)|(?:末端|机械臂)?\s*(?:往|向)?下[移降落压]?)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|米)?', (0, 0, -1), '下降'),
    )
    for pat, (sx, sy, sz), label in axis_rules:
        for m in re.finditer(pat, text):
            mm = _to_mm(m.group(1), m.group(2) or 'mm')
            dx += sx * mm
            dy += sy * mm
            dz += sz * mm
            parts.append(f'{label} {mm:g} mm')
    if parts:
        return [dx, dy, dz], '末端相对平移（' + '、'.join(parts) + '）'
    return None


def _tcp_point(p: list[float], r: list[list[float]], tcp_m: list[float]) -> list[float]:
    return [
        p[k] + r[k][0] * tcp_m[0] + r[k][1] * tcp_m[1] + r[k][2] * tcp_m[2]
        for k in range(3)
    ]


def _damped_position_ik(
    kin,
    target_xyz: list[float],
    target_rpy: list[float],
    start_q: list[float],
    limits: list[tuple[float, float]],
    tcp_m: list[float] | None = None,
    orient_weight: float = 0.02,
    damping: float = 1e-3,
    max_iter: int = 120,
) -> list[float]:
    """Best-effort damped least-squares IK for link6 or TCP tip, always within joint limits."""
    q = [max(lo, min(hi, v)) for v, (lo, hi) in zip(start_q, limits)]
    tcp = tcp_m or [0.0, 0.0, 0.0]
    target_r = matrix(rotation([0.0, 0.0, 0.0] + list(target_rpy)))
    for _ in range(max_iter):
        p, r, origins, axes = kin.forward(q)
        p_tip = _tcp_point(p, r, tcp)
        translation = [a - b for a, b in zip(target_xyz, p_tip)]
        orientation = orientation_error(target_r, r)
        if math.sqrt(sum(v * v for v in translation)) < 0.0005 and math.sqrt(sum(v * v for v in orientation)) < 0.02:
            return q
        # Prioritize reaching target TCP XYZ; softly preserve current approach orientation.
        error = translation + [v * orient_weight for v in orientation]
        columns = [
            cross(axis, [a - b for a, b in zip(p_tip, origin)]) + [v * orient_weight for v in axis]
            for axis, origin in zip(axes, origins)
        ]
        normal = [
            [sum(a * b for a, b in zip(left, right)) + (damping if i == j else 0.0)
             for j, right in enumerate(columns)]
            for i, left in enumerate(columns)
        ]
        rhs = [sum(a * b for a, b in zip(col, error)) for col in columns]
        try:
            delta = linear_solve(normal, rhs)
        except ValueError:
            break
        scale = min(1.0, 0.18 / max(1e-9, max(abs(v) for v in delta)))
        q = [
            max(lo, min(hi, a + b * scale))
            for a, b, (lo, hi) in zip(q, delta, limits)
        ]
    return q


def solve_joint_target_for_pose(
    target_pose: list[float],
    state: dict,
    tcp_offset_mm: list[float] | None = None,
    tip_target_mm: list[float] | None = None,
) -> dict:
    """Solve multi-step IK (with TCP-aware best-effort fallback) so #y1-move-form always receives 6 angles."""
    current, limits = _require_ready_joints(state)
    pose = numbers((state.get('sample') or {}).get('pose'), 6)
    target = numbers(target_pose, 6)
    tcp_m = [float(v) / 1000.0 for v in tcp_offset_mm] if tcp_offset_mm else [0.0, 0.0, 0.0]
    goal_xyz = [float(v) / 1000.0 for v in tip_target_mm] if tip_target_mm else list(target[:3])
    kin = kinematics()
    dist_m = math.dist(target[:3], pose[:3])
    q = list(current)
    ik_note = ''
    exact_ok = False
    if dist_m <= 0.65:
        steps = max(1, min(60, math.ceil(dist_m / 0.015)))
        try:
            for step in range(1, steps + 1):
                alpha = step / steps
                waypoint = [pose[i] + (target[i] - pose[i]) * alpha for i in range(6)]
                q = kin.inverse(waypoint, q)
            exact_ok = True
        except ValueError:
            exact_ok = False
    if exact_ok and any(not (lo <= v <= hi) for v, (lo, hi) in zip(q, limits)):
        exact_ok = False
    if not exact_ok:
        q = _damped_position_ik(kin, goal_xyz, target[3:6], current, limits, tcp_m, orient_weight=0.06)
        fk_best_p, fk_best_r, _, _ = kin.forward(q)
        best_err = math.dist(_tcp_point(fk_best_p, fk_best_r, tcp_m), goal_xyz)
        if best_err > 0.005:
            alt_seed = [
                current[0],
                max(limits[1][0], min(limits[1][1], -0.9)),
                max(limits[2][0], min(limits[2][1], 0.4)),
                current[3],
                current[4],
                current[5],
            ]
            q_alt = _damped_position_ik(kin, goal_xyz, target[3:6], alt_seed, limits, tcp_m, orient_weight=0.06)
            fk_alt_p, fk_alt_r, _, _ = kin.forward(q_alt)
            alt_err = math.dist(_tcp_point(fk_alt_p, fk_alt_r, tcp_m), goal_xyz)
            if alt_err < best_err:
                q = q_alt
                best_err = alt_err
        if best_err > 0.003:
            bent_seed = [
                current[0],
                max(limits[1][0], min(limits[1][1], -1.2)),
                max(limits[2][0], min(limits[2][1], 0.45)),
                max(limits[3][0], min(limits[3][1], 0.7)),
                0.0,
                0.0,
            ]
            for seed_q in (q, bent_seed):
                q_ref = _damped_position_ik(
                    kin, goal_xyz, target[3:6], seed_q, limits, tcp_m,
                    orient_weight=0.002, damping=1e-4, max_iter=160,
                )
                fk_ref_p, fk_ref_r, _, _ = kin.forward(q_ref)
                ref_err = math.dist(_tcp_point(fk_ref_p, fk_ref_r, tcp_m), goal_xyz)
                if ref_err < best_err:
                    q = q_ref
                    best_err = ref_err
    fk_p, fk_r, _, _ = kin.forward(q)
    fk_err_mm = round(math.dist(_tcp_point(fk_p, fk_r, tcp_m), goal_xyz) * 1000.0, 1)
    xyz_mm = [round(v * 1000.0, 1) for v in goal_xyz]
    if fk_err_mm > 5.0:
        ik_note = (f'目标基座坐标 {xyz_mm} mm 超出当前可达范围（距当前末端 {dist_m * 1000:.0f} mm），'
                   f'已写入最接近目标的六轴参考角度（指尖距目标仍差约 {fk_err_mm} mm）')
    elif not exact_ok:
        ik_note = f'已自动微调末端姿态使指尖对准目标 {xyz_mm} mm（指尖位置误差约 {fk_err_mm} mm），请目视核对姿态'
    preview = check_input('move', q, 1, state)
    preview['joint_target_deg'] = [round(math.degrees(v), 3) for v in q]
    preview['fk_error_mm'] = fk_err_mm
    preview['target_xyz_mm'] = xyz_mm
    if ik_note:
        preview['ik_note'] = ik_note
    return preview


def _finalize_joint_preview(deg_values: list[float], label: str, state: dict) -> dict:
    current, _ = _require_ready_joints(state)
    q = [math.radians(float(v)) for v in deg_values]
    preview = check_input('move', q, 1, state)
    preview['joint_target_deg'] = [round(float(v), 3) for v in deg_values]
    fk_p, _, _, _ = kinematics().forward(q)
    pose = (state.get('sample') or {}).get('pose') or [0, 0, 0, 0, 0, 0]
    target_pose = [round(v, 6) for v in fk_p] + [float(v) for v in pose[3:6]]
    return {
        'preview': True, 'mode': 'joint', 'target': target_pose,
        'point': {'name': label, 'depth_mm': None, 'robot_xyz_mm': [round(v * 1000.0, 2) for v in fk_p]},
        'preflight': preview, 'requires_confirmation': True, 'hardware_commands_sent': False,
    }


def _try_llm_text_intent(settings, payload: dict, text: str, current_deg: list[float], state: dict) -> dict | None:
    selected, _ = assistant_models.resolve(settings, payload.get('model_profile'), 0)
    client = ModelClient(selected, retries=1)
    parsed = client.generate_json(TEXT_MOTION_PROMPT, {'instruction': text, 'current_joint_deg': current_deg},
                                  model=selected.text_model)
    if not isinstance(parsed, dict):
        return None
    kind = parsed.get('kind')
    if kind in ('joint_abs', 'joint_rel'):
        target = list(current_deg)
        mapping = parsed.get('joints' if kind == 'joint_abs' else 'deltas')
        if not isinstance(mapping, dict) or not mapping:
            return None
        for k, v in mapping.items():
            idx = int(k) - 1
            if 0 <= idx < 6 and isinstance(v, (int, float)):
                target[idx] = round(float(v) if kind == 'joint_abs' else target[idx] + float(v), 3)
        return _finalize_joint_preview(target, 'AI 解析关节目标', state)
    if kind == 'pose_rel_mm':
        delta = parsed.get('delta_xyz_mm')
        if isinstance(delta, list) and len(delta) == 3 and all(isinstance(v, (int, float)) for v in delta):
            pose = numbers((state.get('sample') or {}).get('pose'), 6)
            target_pose = [pose[i] + float(delta[i]) / 1000.0 for i in range(3)] + pose[3:6]
            preview = solve_joint_target_for_pose(target_pose, state)
            return {
                'preview': True, 'mode': 'pose_relative', 'target': target_pose,
                'point': {'name': f'末端平移 ({delta[0]:+g}, {delta[1]:+g}, {delta[2]:+g}) mm', 'depth_mm': None},
                'preflight': preview, 'requires_confirmation': True, 'hardware_commands_sent': False,
            }
    return None


def build_move_preview(settings, payload: dict, state: dict, handeye) -> dict:
    """Main entry for /api/robot/y1/assistant/move-preview."""
    raw_question = payload.get('question')
    question = _clean_text(raw_question if isinstance(raw_question, str) else '')
    has_point = isinstance(payload.get('image_point'), dict)
    if not question and not has_point:
        raise ValueError('请输入运动意图，例如“移动到确定按钮前方 5 cm”或“把 J1 转到 15 度”')

    if not has_point and question:
        current, _ = _require_ready_joints(state)
        current_deg = [round(math.degrees(v), 3) for v in current]
        direct = _parse_direct_joints_deg(question, current_deg)
        if direct is not None:
            return _finalize_joint_preview(direct[0], direct[1], state)
        rel_pose = _parse_relative_pose_mm(question)
        if rel_pose is not None:
            pose = numbers((state.get('sample') or {}).get('pose'), 6)
            delta_mm, label = rel_pose
            target_pose = [pose[i] + delta_mm[i] / 1000.0 for i in range(3)] + pose[3:6]
            preview = solve_joint_target_for_pose(target_pose, state)
            return {
                'preview': True, 'mode': 'pose_relative', 'target': target_pose,
                'point': {'name': label, 'depth_mm': None,
                          'robot_xyz_mm': [round(v * 1000.0, 2) for v in target_pose[:3]]},
                'preflight': preview, 'requires_confirmation': True, 'hardware_commands_sent': False,
            }
        if not isinstance(payload.get('measurement'), dict) and not _VISUAL_HINT.search(question):
            try:
                llm_res = _try_llm_text_intent(settings, payload, question, current_deg, state)
                if llm_res is not None:
                    return llm_res
            except ModelRequestError:
                pass

    if not isinstance(payload.get('measurement'), dict):
        raise ValueError('视觉目标定位需要先打开奥比中光预览并点击“附上画面”；若只需调整关节或末端位移，可直接说“J1 加 5 度”或“末端往上抬 10 mm”')

    result = locate(settings, payload, state, handeye, single_target=True)
    raw_points = result.get('points') or []
    if not raw_points:
        reason = result.get('observation') or '未能从当前画面定位到清晰目标'
        raise ValueError(f'未能定位目标：{reason}。请说明具体按钮/方位（如“右上角旋钮”）或在附图中点击“标点”')

    chosen = raw_points[0]
    camera_xyz = chosen.get('camera_xyz_mm')
    if not isinstance(camera_xyz, list) or len(camera_xyz) != 3:
        raise ValueError(f'已定位“{chosen.get("name", "目标")}”，但该像素处无有效深度数据（可能反光或过近），请微调视角后更新画面')

    active = handeye.active() if handeye is not None else None
    if not active:
        raise ValueError(f'已定位“{chosen.get("name", "目标")}”（深度 {chosen.get("depth_mm")} mm），但尚未完成手眼标定，请先在相机下方完成手眼标定后再生成六轴角度')

    _require_ready_joints(state)
    pose = numbers((state.get('sample') or {}).get('pose'), 6)
    offset_mm, offset_label = parse_visual_offset_mm(question)
    # Never aim directly for 0 mm surface contact unless the user explicitly specified a depth offset.
    if offset_mm[2] == 0.0:
        offset_mm[2] = -DEFAULT_VISUAL_STANDOFF_MM
        standoff_text = f'默认安全退让 {DEFAULT_VISUAL_STANDOFF_MM:g} mm'
        offset_label = f'{offset_label}、{standoff_text}' if offset_label else standoff_text
    # Interpret left/right/up/down in the displayed image, then undo the view.
    context = payload['measurement']
    if context.get('mirror'):
        offset_mm[0] = -offset_mm[0]
    offset_mm = _rotate_display_offset_mm(offset_mm, context.get('rotation', 0))
    # Lateral (left/right/up/down) offsets are interpreted in the camera view; the depth
    # stand-off is applied along the gripper's own pointing axis (link6 +X), because the
    # camera optical axis is tilted relative to the gripper and would shift the tip height.
    # Always transform camera_xyz using the exact robot pose at the instant the snapshot
    # was captured (if recorded), preventing eye-in-hand drift if the arm moved afterwards.
    photo_pose = _valid_capture_pose(context, pose)
    lateral_camera_xyz = [float(camera_xyz[0]) + offset_mm[0], float(camera_xyz[1]) + offset_mm[1], float(camera_xyz[2])]
    raw_button_xyz_mm = HandEyeCalibration.transform_camera_point(lateral_camera_xyz, photo_pose, active)
    bias_info = load_tip_bias(handeye)
    bias_mm = bias_info['base_bias_mm']
    button_xyz_mm = apply_tip_calibration(raw_button_xyz_mm, bias_info)
    r_pose = rotation(photo_pose)
    tool_x = [r_pose[0], r_pose[3], r_pose[6]]
    horiz = math.hypot(tool_x[0], tool_x[1])
    use_horiz = horiz > 0.3
    approach = [tool_x[0] / horiz, tool_x[1] / horiz, 0.0] if use_horiz else tool_x
    raw_robot_xyz_mm = [round(raw_button_xyz_mm[i] + offset_mm[2] * approach[i], 2) for i in range(3)]
    robot_xyz_mm = apply_tip_calibration(raw_robot_xyz_mm, bias_info)
    target_rpy = [0.0, 0.0, math.atan2(approach[1], approach[0])] if (use_horiz and offset_mm[2] < 0) else [float(v) for v in pose[3:6]]
    tcp_mm = tcp_offset_mm(payload, handeye)
    flange_xyz_mm = _tip_to_flange_xyz_mm(robot_xyz_mm, [0.0, 0.0, 0.0] + target_rpy, tcp_mm)
    point = dict(
        chosen,
        raw_button_xyz_mm=raw_button_xyz_mm,
        raw_robot_xyz_mm=raw_robot_xyz_mm,
        base_bias_mm=bias_mm,
        calibration_mode=bias_info.get('mode', 'none'),
        calibration_pairs=len(bias_info.get('pairs') or []),
        calibration_rms_mm=bias_info.get('rms_error_mm'),
        calibration_rotation_deg=bias_info.get('rotation_deg'),
        button_xyz_mm=button_xyz_mm,
        robot_xyz_mm=robot_xyz_mm,
        flange_target_mm=flange_xyz_mm,
        tcp_offset_mm=tcp_mm,
        offset_camera_mm=offset_mm,
        offset_label=offset_label,
        approach_axis='horizontal_tool_x' if use_horiz else 'tool_x',
    )
    if isinstance(chosen.get('depth_mm'), (int, float)) and chosen['depth_mm'] > 240 and abs(offset_mm[2]) <= 20:
        point['far_range_hint'] = '提示：当前拍照距离较远（>240 mm），建议先移动到前方 5 cm 后更新画面再精对准 1 cm，可将误差压到 ~2 mm 内'
    target = [float(v) / 1000.0 for v in flange_xyz_mm] + target_rpy
    preview = solve_joint_target_for_pose(target, state, tcp_offset_mm=tcp_mm, tip_target_mm=robot_xyz_mm)
    return {
        'preview': True, 'mode': 'visual', 'target': target, 'point': point,
        'preflight': preview, 'requires_confirmation': True, 'hardware_commands_sent': False,
    }
