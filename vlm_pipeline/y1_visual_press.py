"""Autonomous visual-guided Y1 button press and SCPI verification loop.

Executes a closed-loop robotic panel operation:
capture RGB-D snapshot -> VLM + depth localization -> hand-eye transform ->
3-stage safe trajectory IK (standoff -> press -> retreat -> observe) ->
Y1 physical execution (or dry-run) -> independent SCPI state verification ->
reflective retry on failure, with full JSON evidence archival.
"""
from __future__ import annotations

import base64
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error as http_error, request as http_request

from Verification.robot_sdk.runtime.policy import numbers
from Verification.robot_sdk.runtime.pose_motion import rotation
from Verification.services.button_localization import locate
from Verification.services.handeye_calibration import HandEyeCalibration
from Verification.services.y1_motion_preview import (
    _tip_to_flange_xyz_mm,
    apply_tip_calibration,
    load_tip_bias,
    solve_joint_target_for_pose,
    tcp_offset_mm,
)

# Built-in SDS1102A panel priors + independent SCPI verification contracts.
PANEL_BUTTON_PROFILES: dict[str, dict[str, Any]] = {
    "CH1": {
        "label": "第一通道键 (CH1)",
        "question": "请定位示波器垂直控制区第一通道的数字按键“1”（位于 CH1 垂直旋钮下方、CH2 按键左侧）",
        "pre_scpi": ["C1:TRA OFF"],
        "verify_scpi": "C1:TRA?",
        "expected_contains": "ON",
        "guard_scpi": "C2:TRA?",
        "standoff_mm": 40.0,
        "press_depth_mm": 2.0,
    },
    "CH2": {
        "label": "第二通道键 (CH2)",
        "question": "请定位示波器垂直控制区第二通道的数字按键“2”（位于 CH2 垂直旋钮下方、CH1 按键右侧）",
        "pre_scpi": ["C2:TRA OFF"],
        "verify_scpi": "C2:TRA?",
        "expected_contains": "ON",
        "guard_scpi": "C1:TRA?",
        "standoff_mm": 40.0,
        "press_depth_mm": 2.0,
    },
    "Default": {
        "label": "恢复默认设置键 (Default)",
        "question": "请定位示波器面板右上角区域印有 Default 或 Default Setup 的恢复默认设置实体按键",
        "pre_scpi": ["TDIV 5MS"],
        "verify_scpi": "TDIV?",
        "expected_not_contains": "5.00E-03",
        "guard_scpi": None,
        "standoff_mm": 40.0,
        "press_depth_mm": 2.0,
    },
    "Auto": {
        "label": "自动设置键 (Auto)",
        "question": "请定位示波器面板右上角区域印有 Auto 或 Auto Setup 的自动设置实体按键",
        "pre_scpi": ["TDIV 50MS"],
        "verify_scpi": "TDIV?",
        "expected_not_contains": "5.00E-02",
        "guard_scpi": None,
        "standoff_mm": 40.0,
        "press_depth_mm": 2.0,
    },
    "Run/Stop": {
        "label": "运行/停止采集键 (Run/Stop)",
        "question": "请定位示波器面板右上角印有 Run/Stop 的运行停止实体按键",
        "pre_scpi": [],
        "verify_scpi": "INR?",
        "expected_contains": None,
        "guard_scpi": None,
        "standoff_mm": 40.0,
        "press_depth_mm": 2.0,
    },
}

MIN_SAFE_DEPTH_MM = 120.0
MAX_SAFE_DEPTH_MM = 650.0
MAX_PRESS_DEPTH_MM = 8.0
MIN_STANDOFF_MM = 15.0
MAX_STANDOFF_MM = 120.0
DEFAULT_TRANSIT_RETREAT_MM = 90.0
MIN_TRANSIT_RETREAT_MM = 60.0
MAX_TRANSIT_RETREAT_MM = 180.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResistanceStopError(RuntimeError):
    """Raised when real-time joint effort or motor current exceeds safety threshold."""

    def __init__(self, message: str, info: dict[str, Any]) -> None:
        super().__init__(message)
        self.info = info


def _finite_vec6(values: Any) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) < 6:
        return []
    out: list[float] = []
    for v in values[:6]:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return []
        out.append(float(v))
    return out


def capture_resistance_baseline(state: dict[str, Any]) -> dict[str, list[float]]:
    """Extract finite 6-axis effort and motor current arrays as hover baseline."""
    sample = (state.get("sample") or {}) if isinstance(state, dict) else {}
    return {
        "effort": _finite_vec6(sample.get("effort")),
        "current": _finite_vec6(sample.get("current")),
    }


def check_resistance(
    state: dict[str, Any],
    baseline: dict[str, list[float]],
    max_effort_delta: float,
    max_current_delta: float,
) -> dict[str, Any] | None:
    """Return trigger details if any joint effort/current delta exceeds threshold."""
    sample = (state.get("sample") or {}) if isinstance(state, dict) else {}
    for kind, thr in (("effort", max_effort_delta), ("current", max_current_delta)):
        base = baseline.get(kind) or []
        cur = _finite_vec6(sample.get(kind))
        if len(base) == 6 and len(cur) == 6:
            for idx, (b_val, c_val) in enumerate(zip(base, cur), 1):
                delta = abs(c_val - b_val)
                if delta > thr:
                    return {
                        "kind": kind,
                        "joint": idx,
                        "delta": round(delta, 3),
                        "threshold": thr,
                        "value": round(c_val, 3),
                        "baseline": round(b_val, 3),
                    }
    return None


class _CameraBridgeClient:
    """Talks strictly to the local loopback RGB-D service on 127.0.0.1:8136."""

    def __init__(self, platform_port: int = 8134) -> None:
        self.origin = f"http://127.0.0.1:{int(platform_port)}"
        self.owner = "y1-visual-press"
        self.token = ""

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 8.0) -> dict[str, Any]:
        headers = {"Origin": self.origin}
        if self.token:
            headers["X-Camera-Token"] = self.token
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = http_request.Request(f"http://127.0.0.1:8136/{path.lstrip('/')}", data=data, headers=headers, method=method)
        opener = http_request.build_opener(http_request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read(6_000_001)
                if len(raw) > 6_000_000:
                    raise ValueError("相机响应数据过大")
                return json.loads(raw.decode("utf-8"))
        except http_error.HTTPError as exc:
            try:
                msg = json.loads(exc.read(4000).decode("utf-8", errors="replace")).get("error")
            except Exception:
                msg = None
            raise ValueError(msg or f"相机服务请求失败（HTTP {exc.code}）") from None
        except (OSError, http_error.URLError) as exc:
            raise ValueError("本机深度相机服务未运行，请先打开相机服务") from exc

    def capture_snapshot(self, device_id: str | None = None) -> dict[str, Any]:
        if not self.token:
            session = self._call("GET", "session", timeout=3.0)
            self.token = str(session.get("token") or "")
            if not self.token:
                raise ValueError("未获取到本机相机服务令牌")
        status = self._call("GET", "status", timeout=3.0)
        if not status.get("fresh") or not status.get("owned"):
            body: dict[str, Any] = {"streams": "rgbd"}
            if device_id:
                body["device_id"] = device_id
            self._call("POST", "start", body, timeout=8.0)
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline:
                status = self._call("GET", "status", timeout=3.0)
                if status.get("fresh") and status.get("owned"):
                    break
                if status.get("state") == "error":
                    raise ValueError(str(status.get("message") or "相机启动失败"))
                time.sleep(0.25)
            else:
                raise ValueError("等待深度相机出帧超时，请检查 D435i 连接")
        snap = self._call("POST", "snapshot", {}, timeout=6.0)
        frame = snap.get("frame") or {}
        if not snap.get("snapshot_id") or not frame.get("color"):
            raise ValueError("相机快照缺少彩色图像")
        return {
            "snapshot_id": snap["snapshot_id"],
            "token": self.token,
            "owner": self.owner,
            "frame": frame,
        }

    def stop(self) -> None:
        if self.token:
            try:
                self._call("POST", "stop", {}, timeout=3.0)
            except Exception:
                pass


class Y1VisualPressService:
    """Orchestrates autonomous visual button press and SCPI closed-loop verification."""

    def __init__(
        self,
        settings,
        y1_robot,
        device_connections=None,
        handeye: HandEyeCalibration | None = None,
        camera_client=None,
        locate_fn=None,
    ) -> None:
        self.settings = settings
        self.y1_robot = y1_robot
        self.device_connections = device_connections
        robot_root = getattr(y1_robot, "root", None)
        self.handeye = handeye or (
            HandEyeCalibration(robot_root) if isinstance(robot_root, (str, Path)) else None
        )
        self.camera = camera_client or _CameraBridgeClient(getattr(settings, "port", 8134))
        self.locate_fn = locate_fn or locate

    @staticmethod
    def list_profiles() -> list[dict[str, Any]]:
        return [{"key": key, **value} for key, value in PANEL_BUTTON_PROFILES.items()]

    def _require_robot_ready(self, dry_run: bool) -> dict[str, Any]:
        if self.y1_robot is None:
            raise ValueError("本机 Y1 机械臂服务不可用")
        state = self.y1_robot.status()
        if not state.get("connected") or not state.get("fresh"):
            raise ValueError("请先连接 Y1 机械臂并取得有效实时反馈")
        if not dry_run:
            if not state.get("gate"):
                raise ValueError("请先在 Y1 控制台使能机械臂；自主按压不会自动上电使能")
            if state.get("control_mode") != "NRT_JOINT_POSITION":
                raise ValueError("自主按压需要 NRT_JOINT_POSITION 关节控制模式")
            if state.get("motion_blockers"):
                raise ValueError("机械臂不满足运动条件：" + "；".join(state["motion_blockers"]))
        return state

    def _send_scpi(self, device_id: int | None, command: str | None, timeout: int = 10) -> str | None:
        if not device_id or not command or self.device_connections is None:
            return None
        return str(self.device_connections.send_scpi(int(device_id), command, timeout))

    @staticmethod
    def _check_scpi_expectation(
        response: str | None,
        expected_contains: str | None,
        expected_not_contains: str | None,
        before_guard: str | None,
        after_guard: str | None,
    ) -> tuple[bool, str]:
        if before_guard is not None and after_guard is not None and before_guard.strip() != after_guard.strip():
            return False, f"邻键保护校验失败：保护通道状态由 {before_guard!r} 变为 {after_guard!r}"
        if response is None:
            return True, "未绑定 SCPI 仪器，跳过远程状态校验"
        upper = response.upper()
        if expected_contains and expected_contains.upper() not in upper:
            return False, f"状态回读 {response!r} 未包含期望标记 {expected_contains!r}"
        if expected_not_contains and expected_not_contains.upper() in upper:
            return False, f"状态回读 {response!r} 仍保持旧状态 {expected_not_contains!r}"
        return True, f"SCPI 状态核验通过：{response}"

    def _execute_joint_sequence(
        self,
        steps: list[dict[str, Any]],
        user_id: str,
        token: str,
        speed_ratio: float,
        resistance_guard: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state = self._require_robot_ready(dry_run=False)
        current = numbers((state.get("sample") or {}).get("position"), 6)
        limits = state.get("limits_rad")
        rows = self.y1_robot._flow_rows({"steps": steps}, current, limits)
        reply = self.y1_robot.command("program", user_id, token, rows, speed_ratio)
        program_id = reply.get("id")
        if not program_id:
            raise ValueError("Y1 未返回程序执行标识，无法确认按压动作完成")
        deadline = time.monotonic() + min(180.0, max(30.0, len(rows) * 1.2 + 25.0))
        while time.monotonic() < deadline:
            cur = self.y1_robot.status()
            if not cur.get("connected") or not cur.get("fresh") or not cur.get("gate"):
                raise ValueError("执行期间 Y1 反馈或使能中断")
            if resistance_guard:
                hit = check_resistance(
                    cur,
                    resistance_guard["baseline"],
                    resistance_guard["max_effort_delta"],
                    resistance_guard["max_current_delta"],
                )
                if hit:
                    try:
                        self.y1_robot.command("stop", user_id, token)
                    except Exception:
                        pass
                    raise ResistanceStopError(
                        f"检测到 J{hit['joint']} 阻力突变（{hit['kind']} 增量 {hit['delta']} 超过阈值 {hit['threshold']}），已急停并退回",
                        hit,
                    )
            prog = cur.get("program") or {}
            if prog.get("program_id") == program_id:
                phase = prog.get("phase")
                if phase == "completed":
                    return {
                        "program_id": program_id,
                        "frames": len(rows),
                        "final_position": (cur.get("sample") or {}).get("position"),
                    }
                if phase in ("paused", "cancelled", "error"):
                    raise ValueError(f"Y1 轨迹未完成：{prog.get('reason') or phase}")
            time.sleep(0.05)
        raise ValueError("Y1 自主按压轨迹等待超时")

    def _save_evidence(self, name: str, record: dict[str, Any]) -> str:
        out_dir = Path(self.settings.root) / "outputs" / "visual_press_runs"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)[:40]
        path = out_dir / f"{stamp}_{safe_name}.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)

    def _locate_from_snapshot(
        self,
        question: str,
        snap: dict[str, Any],
        photo_pose: list[float],
        live_state: dict[str, Any],
        active_handeye: dict[str, Any],
        model_profile: str | None,
        rotation_deg: int,
        mirror: bool,
    ) -> tuple[dict[str, Any], float, list[float], list[float], list[float]]:
        """Locate one target button from an already-captured RGB-D snapshot and return base-frame XYZ."""
        frame = snap["frame"]
        color_b64 = frame["color"]
        image_data_url = color_b64 if color_b64.startswith("data:") else f"data:image/jpeg;base64,{color_b64}"
        loc_payload = {
            "question": question,
            "image": image_data_url,
            "model_profile": model_profile,
            "measurement": {
                "snapshot_id": snap["snapshot_id"],
                "camera_token": snap["token"],
                "token": snap["token"],
                "owner": snap["owner"],
                "rotation": rotation_deg,
                "mirror": mirror,
                "capture_pose": photo_pose,
                "frame": frame,
            },
        }
        loc_res = self.locate_fn(self.settings, loc_payload, live_state, self.handeye, single_target=True)
        pts = loc_res.get("points") or []
        if not pts:
            raise ValueError(f"视觉未定位到目标：{loc_res.get('observation') or '无候选'}")
        chosen = pts[0]
        camera_xyz = chosen.get("camera_xyz_mm")
        depth_mm = chosen.get("depth_mm")
        if not isinstance(camera_xyz, list) or len(camera_xyz) != 3 or not isinstance(depth_mm, (int, float)):
            raise ValueError(f"目标“{chosen.get('name')}”缺少有效深度")
        if not (MIN_SAFE_DEPTH_MM <= float(depth_mm) <= MAX_SAFE_DEPTH_MM):
            raise ValueError(f"目标深度 {depth_mm:.1f} mm 超出安全区间 [{MIN_SAFE_DEPTH_MM}, {MAX_SAFE_DEPTH_MM}] mm")
        raw_button_xyz_mm = HandEyeCalibration.transform_camera_point(camera_xyz, photo_pose, active_handeye)
        button_xyz_mm = apply_tip_calibration(raw_button_xyz_mm, load_tip_bias(self.handeye))
        r_pose = rotation(photo_pose)
        tool_x = [r_pose[0], r_pose[3], r_pose[6]]
        horiz = math.hypot(tool_x[0], tool_x[1])
        approach = [tool_x[0] / horiz, tool_x[1] / horiz, 0.0] if horiz > 0.3 else tool_x
        return chosen, float(depth_mm), photo_pose, button_xyz_mm, approach

    def _capture_and_locate(
        self,
        question: str,
        live_state: dict[str, Any],
        active_handeye: dict[str, Any],
        camera_device_id: str | None,
        model_profile: str | None,
        rotation_deg: int,
        mirror: bool,
    ) -> tuple[dict[str, Any], float, list[float], list[float], list[float]]:
        """Capture one RGB-D snapshot, locate the target button, and return base-frame XYZ."""
        photo_pose = numbers((live_state.get("sample") or {}).get("pose"), 6)
        snap = self.camera.capture_snapshot(device_id=camera_device_id)
        return self._locate_from_snapshot(
            question, snap, photo_pose, live_state, active_handeye, model_profile, rotation_deg, mirror
        )

    def _solve_retreat_q(
        self,
        button_xyz_mm: list[float],
        tool_x: list[float],
        retreat_mm: float,
        ref_pose: list[float],
        live_state: dict[str, Any],
        tcp_mm: list[float],
        max_fk_error_mm: float,
        fallback_q: list[float],
    ) -> tuple[list[float], list[float], bool]:
        """Solve a large backward clearance pose along -tool_x; fall back safely if unreachable."""
        retreat_tip_mm = [round(button_xyz_mm[i] - retreat_mm * tool_x[i], 2) for i in range(3)]
        try:
            q, _ = self._solve_tip_ik(
                retreat_tip_mm, ref_pose, live_state, tcp_mm, max(max_fk_error_mm, 8.0), "安全退离点"
            )
            return q, retreat_tip_mm, True
        except Exception:
            return list(fallback_q), retreat_tip_mm, False

    def _prepare_batch_targets(
        self,
        buttons: list[str],
        payload: dict[str, Any],
        live_state: dict[str, Any],
        active_handeye: dict[str, Any],
    ) -> tuple[str, dict[str, dict[str, Any]]]:
        """Capture a single RGB-D snapshot at observe pose and solve 3D targets for all buttons."""
        photo_pose = numbers((live_state.get("sample") or {}).get("pose"), 6)
        snap = self.camera.capture_snapshot(device_id=payload.get("camera_device_id"))
        rotation_deg = int(payload.get("rotation", 0))
        mirror = bool(payload.get("mirror", False))
        model_profile = payload.get("model_profile")
        resolved: dict[str, dict[str, Any]] = {}
        for btn in buttons:
            key = str(btn).strip()
            if key in resolved:
                continue
            profile = PANEL_BUTTON_PROFILES.get(key, {})
            question = str(profile.get("question") or f"请定位示波器面板上的 {key} 按键").strip()
            chosen, depth_mm, p_pose, btn_xyz, tool_x = self._locate_from_snapshot(
                question, snap, photo_pose, live_state, active_handeye, model_profile, rotation_deg, mirror
            )
            resolved[key] = {
                "snapshot_id": snap["snapshot_id"],
                "chosen": chosen,
                "depth_mm": depth_mm,
                "photo_pose": p_pose,
                "button_xyz_mm": btn_xyz,
                "approach": tool_x,
            }
        return str(snap["snapshot_id"]), resolved

    @staticmethod
    def _solve_tip_ik(
        tip_mm: list[float],
        ref_pose: list[float],
        live_state: dict[str, Any],
        tcp_mm: list[float],
        max_fk_error_mm: float,
        label: str,
    ) -> tuple[list[float], dict[str, Any]]:
        flange_mm = _tip_to_flange_xyz_mm(tip_mm, ref_pose, tcp_mm)
        target = [v / 1000.0 for v in flange_mm] + ref_pose[3:6]
        ik = solve_joint_target_for_pose(target, live_state, tcp_offset_mm=tcp_mm, tip_target_mm=tip_mm)
        if ik.get("fk_error_mm", 999) > max_fk_error_mm or not ik.get("ok", True):
            raise ValueError(f"{label}逆解超差或越限（残差 {ik.get('fk_error_mm')} mm）")
        return [math.radians(v) for v in ik["joint_target_deg"]], ik

    @staticmethod
    def _probe_depths(start_mm: float, target_mm: float, step_mm: float) -> list[float]:
        low = min(start_mm, target_mm)
        high = min(MAX_PRESS_DEPTH_MM, target_mm)
        depths: list[float] = []
        cur = low
        while cur < high - 1e-6:
            depths.append(round(cur, 2))
            cur += step_mm
        depths.append(round(high, 2))
        return depths

    @staticmethod
    def _parse_press_options(payload: dict[str, Any]) -> dict[str, Any]:
        """Clamp and normalize visual press parameters with built-in button profile defaults."""
        button_key = str(payload.get("button") or "CH1").strip()
        profile = PANEL_BUTTON_PROFILES.get(button_key, {})
        standoff_mm = max(
            MIN_STANDOFF_MM,
            min(float(payload.get("standoff_mm", profile.get("standoff_mm", 40.0))), MAX_STANDOFF_MM),
        )
        return {
            "button_key": button_key,
            "profile": profile,
            "question": str(payload.get("question") or profile.get("question") or f"请定位示波器面板上的 {button_key} 按键").strip(),
            "device_id": payload.get("device_id"),
            "camera_device_id": payload.get("camera_device_id"),
            "model_profile": payload.get("model_profile"),
            "dry_run": bool(payload.get("dry_run", True)),
            "speed_ratio": max(0.05, min(float(payload.get("speed_ratio", 0.18)), 0.4)),
            "standoff_mm": standoff_mm,
            "base_press_mm": max(-5.0, min(float(payload.get("press_depth_mm", profile.get("press_depth_mm", 2.0))), MAX_PRESS_DEPTH_MM)),
            "max_fk_error_mm": max(1.0, min(float(payload.get("max_fk_error_mm", 5.0)), 15.0)),
            "max_attempts": max(1, min(int(payload.get("max_attempts", 2)), 3)),
            "retry_step_mm": max(0.0, min(float(payload.get("retry_depth_increment_mm", 1.5)), 2.5)),
            "rotation_deg": int(payload.get("rotation", 0)),
            "mirror": bool(payload.get("mirror", False)),
            "close_range_recheck": bool(payload.get("close_range_recheck", True)),
            "step_probe": bool(payload.get("step_probe", True)),
            "probe_start_mm": max(-10.0, min(float(payload.get("probe_start_mm", -2.0)), 2.0)),
            "probe_step_mm": max(0.5, min(float(payload.get("probe_step_mm", 1.5)), 3.0)),
            "resistance_guard": bool(payload.get("resistance_guard", True)),
            "max_effort_delta": max(0.3, min(float(payload.get("max_effort_delta", 2.5)), 15.0)),
            "max_current_delta": max(0.2, min(float(payload.get("max_current_delta", 1.5)), 10.0)),
            "return_to_observe": bool(payload.get("return_to_observe", True)),
            "retreat_mm": max(
                max(standoff_mm, MIN_TRANSIT_RETREAT_MM),
                min(float(payload.get("retreat_distance_mm", DEFAULT_TRANSIT_RETREAT_MM)), MAX_TRANSIT_RETREAT_MM),
            ),
            "precomputed_target": payload.get("precomputed_target") if isinstance(payload.get("precomputed_target"), dict) else None,
            "pre_scpi": payload.get("pre_scpi", profile.get("pre_scpi") or []),
            "verify_scpi": payload.get("verify_scpi", profile.get("verify_scpi")),
            "expected_contains": payload.get("expected_contains", profile.get("expected_contains")),
            "expected_not_contains": payload.get("expected_not_contains", profile.get("expected_not_contains")),
            "guard_scpi": payload.get("guard_scpi", profile.get("guard_scpi")),
        }

    def _build_press_guard(self, opts: dict[str, Any]) -> dict[str, Any] | None:
        hover_state = self._require_robot_ready(dry_run=False)
        baseline = capture_resistance_baseline(hover_state)
        if not opts["resistance_guard"] or not (baseline.get("effort") or baseline.get("current")):
            return None
        return {
            "baseline": baseline,
            "max_effort_delta": opts["max_effort_delta"],
            "max_current_delta": opts["max_current_delta"],
        }

    def _try_close_range_recheck(
        self,
        opts: dict[str, Any],
        plan: dict[str, Any],
        attempt_press_mm: float,
        active_handeye: dict[str, Any],
        tcp_mm: list[float],
        observe_joints: list[float],
        attempt_log: dict[str, Any],
    ) -> None:
        """Optionally recapture at standoff distance to refine 3D button coordinates."""
        try:
            near_state = self._require_robot_ready(dry_run=False)
            near_chosen, near_depth, near_pose, near_xyz, near_tool_x = self._capture_and_locate(
                opts["question"],
                near_state,
                active_handeye,
                opts["camera_device_id"],
                opts["model_profile"],
                opts["rotation_deg"],
                opts["mirror"],
            )
            delta_mm = round(math.dist(near_xyz, plan["button_xyz_mm"]), 2)
            approach_tip = [round(near_xyz[i] - opts["standoff_mm"] * near_tool_x[i], 2) for i in range(3)]
            press_tip = [round(near_xyz[i] + attempt_press_mm * near_tool_x[i], 2) for i in range(3)]
            approach_q, _ = self._solve_tip_ik(approach_tip, near_pose, near_state, tcp_mm, opts["max_fk_error_mm"], "近距预备点")
            press_q, press_ik = self._solve_tip_ik(press_tip, near_pose, near_state, tcp_mm, opts["max_fk_error_mm"], "近距按压点")
            retreat_q, _, retreat_ok = self._solve_retreat_q(
                near_xyz, near_tool_x, opts["retreat_mm"], near_pose, near_state, tcp_mm, opts["max_fk_error_mm"], observe_joints
            )
            plan.update(
                button_xyz_mm=near_xyz,
                photo_pose=near_pose,
                tool_x=near_tool_x,
                live_state=near_state,
                approach_q=approach_q,
                press_q=press_q,
                retreat_q=retreat_q,
                retreat_ok=retreat_ok,
            )
            attempt_log["close_range_recheck"] = {
                "status": "refined",
                "target_name": near_chosen.get("name"),
                "color_pixel": near_chosen.get("color_pixel"),
                "depth_mm": round(near_depth, 2),
                "button_xyz_mm": [round(float(v), 2) for v in near_xyz],
                "delta_mm": delta_mm,
            }
            attempt_log["press_tip_mm"] = press_tip
            attempt_log["press_joint_deg"] = press_ik["joint_target_deg"]
            attempt_log["press_fk_error_mm"] = press_ik["fk_error_mm"]
        except Exception as exc:
            attempt_log["close_range_recheck"] = {"status": "fallback", "reason": str(exc)}

    def _run_step_probe(
        self,
        opts: dict[str, Any],
        plan: dict[str, Any],
        attempt_press_mm: float,
        tcp_mm: list[float],
        before_verify: str | None,
        before_guard: str | None,
        user_id: str,
        controller_token: str,
        attempt_log: dict[str, Any],
    ) -> tuple[bool, str, str | None, str | None]:
        """Incrementally probe forward and stop immediately upon SCPI state trigger or resistance spike."""
        press_guard = self._build_press_guard(opts)
        probe_depths = self._probe_depths(opts["probe_start_mm"], attempt_press_mm, opts["probe_step_mm"])
        probe_steps_log: list[dict[str, Any]] = []
        after_verify, after_guard = before_verify, before_guard
        ok, reason = False, "步进微推未触发目标状态变化"
        motion_res: dict[str, Any] = {"dry_run": False, "mode": "step_probe", "steps_executed": 0}
        probe_speed = max(0.05, opts["speed_ratio"] * 0.5)

        for d_mm in probe_depths:
            step_tip = [round(plan["button_xyz_mm"][i] + d_mm * plan["tool_x"][i], 2) for i in range(3)]
            step_q, step_ik = self._solve_tip_ik(
                step_tip, plan["photo_pose"], plan["live_state"], tcp_mm, opts["max_fk_error_mm"], f"微推 {d_mm:g} mm"
            )
            try:
                step_motion = self._execute_joint_sequence(
                    [{"point_name": f"{opts['button_key']}-微推{d_mm:g}mm", "position": step_q, "speed_ratio": probe_speed, "dwell_seconds": 0.15}],
                    user_id,
                    controller_token,
                    probe_speed,
                    resistance_guard=press_guard,
                )
            except ResistanceStopError as res_exc:
                attempt_log["resistance_stop"] = res_exc.info
                probe_steps_log.append({
                    "depth_mm": d_mm,
                    "fk_error_mm": step_ik["fk_error_mm"],
                    "triggered": False,
                    "resistance_stop": res_exc.info,
                    "reason": str(res_exc),
                })
                ok, reason = False, str(res_exc)
                break
            motion_res["steps_executed"] += 1
            motion_res["last_program_id"] = step_motion.get("program_id")
            time.sleep(0.2)
            after_verify = self._send_scpi(opts["device_id"], opts["verify_scpi"])
            after_guard = self._send_scpi(opts["device_id"], opts["guard_scpi"])
            ok, reason = self._check_scpi_expectation(
                after_verify, opts["expected_contains"], opts["expected_not_contains"], before_guard, after_guard
            )
            probe_steps_log.append({
                "depth_mm": d_mm,
                "fk_error_mm": step_ik["fk_error_mm"],
                "scpi_after": after_verify,
                "guard_after": after_guard,
                "triggered": ok,
                "reason": reason,
            })
            if ok:
                attempt_log["triggered_at_depth_mm"] = d_mm
                break
            if before_guard is not None and after_guard is not None and before_guard.strip() != after_guard.strip():
                break

        attempt_log["probe_steps"] = probe_steps_log
        attempt_log["motion"] = motion_res
        return ok, reason, after_verify, after_guard

    def _run_direct_press(
        self,
        opts: dict[str, Any],
        plan: dict[str, Any],
        moved_from_observe: bool,
        observe_joints: list[float],
        before_verify: str | None,
        before_guard: str | None,
        user_id: str,
        controller_token: str,
        attempt_log: dict[str, Any],
    ) -> tuple[bool, str, str | None, str | None, bool]:
        """Execute a direct standoff-press-retreat sequence with resistance guard."""
        press_guard = self._build_press_guard(opts)
        key, spd = opts["button_key"], opts["speed_ratio"]
        if moved_from_observe:
            traj_steps = [{"point_name": f"{key}-按压", "position": plan["press_q"], "speed_ratio": max(0.05, spd * 0.6), "dwell_seconds": 0.25}]
        else:
            retract_pos = plan["retreat_q"] if plan["retreat_ok"] else plan["approach_q"]
            traj_steps = [
                {"point_name": f"{key}-预备", "position": plan["approach_q"], "speed_ratio": spd, "dwell_seconds": 0.3},
                {"point_name": f"{key}-按压", "position": plan["press_q"], "speed_ratio": max(0.05, spd * 0.6), "dwell_seconds": 0.25},
                {"point_name": f"{key}-退离", "position": retract_pos, "speed_ratio": spd, "dwell_seconds": 0.2},
            ]
            if opts["return_to_observe"]:
                traj_steps.append({"point_name": f"{key}-归位", "position": list(observe_joints), "speed_ratio": spd, "dwell_seconds": 0.2})
        try:
            motion_res = self._execute_joint_sequence(traj_steps, user_id, controller_token, spd, resistance_guard=press_guard)
            attempt_log["motion"] = {"dry_run": False, **motion_res}
            time.sleep(0.35)
            after_verify = self._send_scpi(opts["device_id"], opts["verify_scpi"]) if opts["device_id"] else None
            after_guard = self._send_scpi(opts["device_id"], opts["guard_scpi"]) if opts["device_id"] else None
            ok, reason = self._check_scpi_expectation(
                after_verify, opts["expected_contains"], opts["expected_not_contains"], before_guard, after_guard
            )
            return ok, reason, after_verify, after_guard, moved_from_observe
        except ResistanceStopError as res_exc:
            attempt_log["resistance_stop"] = res_exc.info
            attempt_log["motion"] = {"dry_run": False, "aborted": True}
            return False, str(res_exc), before_verify, before_guard, True

    def _prepare_attempt_plan(
        self,
        opts: dict[str, Any],
        attempt_idx: int,
        attempt_press_mm: float,
        active_handeye: dict[str, Any],
        tcp_mm: list[float],
        observe_joints: list[float],
        attempt_log: dict[str, Any],
    ) -> dict[str, Any]:
        """Resolve button 3D coordinates and solve approach, press, and retreat joint targets."""
        live_state = self._require_robot_ready(dry_run=opts["dry_run"])
        pre = opts["precomputed_target"]
        if attempt_idx == 1 and pre is not None:
            chosen, depth_mm = pre["chosen"], float(pre["depth_mm"])
            photo_pose, button_xyz_mm, tool_x = list(pre["photo_pose"]), list(pre["button_xyz_mm"]), list(pre["approach"])
            attempt_log.update(target_source="shared_snapshot", shared_snapshot_id=pre.get("snapshot_id"))
        else:
            chosen, depth_mm, photo_pose, button_xyz_mm, tool_x = self._capture_and_locate(
                opts["question"], live_state, active_handeye, opts["camera_device_id"],
                opts["model_profile"], opts["rotation_deg"], opts["mirror"],
            )
            attempt_log["target_source"] = "live_capture"

        approach_tip = [round(button_xyz_mm[i] - opts["standoff_mm"] * tool_x[i], 2) for i in range(3)]
        press_tip = [round(button_xyz_mm[i] + attempt_press_mm * tool_x[i], 2) for i in range(3)]
        approach_q, approach_ik = self._solve_tip_ik(approach_tip, photo_pose, live_state, tcp_mm, opts["max_fk_error_mm"], "预备点")
        press_q, press_ik = self._solve_tip_ik(press_tip, photo_pose, live_state, tcp_mm, opts["max_fk_error_mm"], "按压点")
        retreat_q, retreat_tip, retreat_ok = self._solve_retreat_q(
            button_xyz_mm, tool_x, opts["retreat_mm"], photo_pose, live_state, tcp_mm, opts["max_fk_error_mm"], observe_joints
        )
        attempt_log.update({
            "target_name": chosen.get("name"),
            "color_pixel": chosen.get("color_pixel"),
            "depth_mm": round(depth_mm, 2),
            "button_xyz_mm": [round(float(v), 2) for v in button_xyz_mm],
            "approach_tip_mm": approach_tip,
            "press_tip_mm": press_tip,
            "retreat_tip_mm": retreat_tip,
            "retreat_distance_mm": round(opts["retreat_mm"], 2),
            "return_to_observe": opts["return_to_observe"],
            "approach_joint_deg": approach_ik["joint_target_deg"],
            "press_joint_deg": press_ik["joint_target_deg"],
            "approach_fk_error_mm": approach_ik["fk_error_mm"],
            "press_fk_error_mm": press_ik["fk_error_mm"],
        })
        return {
            "button_xyz_mm": button_xyz_mm, "photo_pose": photo_pose, "tool_x": tool_x, "live_state": live_state,
            "approach_q": approach_q, "press_q": press_q, "retreat_q": retreat_q, "retreat_ok": retreat_ok,
        }

    def execute_visual_press(
        self,
        payload: dict[str, Any],
        user_id: str = "system",
        controller_token: str = "",
    ) -> dict[str, Any]:
        """Run one closed-loop visual-press + SCPI verification cycle (with retry)."""
        started_at = time.monotonic()
        opts = self._parse_press_options(payload)
        active_handeye = self.handeye.active() if self.handeye is not None else None
        if not active_handeye:
            raise ValueError("尚未激活手眼标定外参，请先使用当前相机完成手眼标定")

        state = self._require_robot_ready(dry_run=opts["dry_run"])
        raw_obs_q = payload.get("observe_joints")
        observe_joints = (
            numbers(raw_obs_q, 6)
            if isinstance(raw_obs_q, (list, tuple)) and len(raw_obs_q) == 6
            else numbers((state.get("sample") or {}).get("position"), 6)
        )
        tcp_mm = tcp_offset_mm(payload, self.handeye)

        pre_setup_logs = []
        if not opts["dry_run"] and opts["device_id"] and opts["pre_scpi"]:
            for cmd in opts["pre_scpi"]:
                pre_setup_logs.append({"command": cmd, "response": self._send_scpi(opts["device_id"], cmd)})
            time.sleep(0.3)

        before_verify = self._send_scpi(opts["device_id"], opts["verify_scpi"]) if opts["device_id"] else None
        before_guard = self._send_scpi(opts["device_id"], opts["guard_scpi"]) if opts["device_id"] else None
        attempts: list[dict[str, Any]] = []
        overall_ok, final_reason = False, ""

        for attempt_idx in range(1, opts["max_attempts"] + 1):
            attempt_press_mm = min(MAX_PRESS_DEPTH_MM, opts["base_press_mm"] + (attempt_idx - 1) * opts["retry_step_mm"])
            attempt_log: dict[str, Any] = {
                "attempt": attempt_idx,
                "press_depth_mm": round(attempt_press_mm, 2),
                "standoff_mm": round(opts["standoff_mm"], 2),
                "started_at": _now_iso(),
            }
            try:
                plan = self._prepare_attempt_plan(
                    opts, attempt_idx, attempt_press_mm, active_handeye, tcp_mm, observe_joints, attempt_log
                )
                if opts["dry_run"]:
                    attempt_log.update(
                        motion={"dry_run": True, "status": "planned_only"},
                        verified=True,
                        reason="预演模式：视觉定位、深度与三段安全轨迹逆解全部通过（未发送机械臂指令）",
                    )
                    attempts.append(attempt_log)
                    overall_ok, final_reason = True, attempt_log["reason"]
                    break

                moved_from_observe = False
                try:
                    if opts["close_range_recheck"]:
                        self._execute_joint_sequence(
                            [{"point_name": f"{opts['button_key']}-预备", "position": plan["approach_q"], "speed_ratio": opts["speed_ratio"], "dwell_seconds": 0.25}],
                            user_id, controller_token, opts["speed_ratio"],
                        )
                        moved_from_observe = True
                        self._try_close_range_recheck(opts, plan, attempt_press_mm, active_handeye, tcp_mm, observe_joints, attempt_log)

                    if opts["step_probe"] and opts["device_id"] and opts["verify_scpi"]:
                        if not moved_from_observe:
                            self._execute_joint_sequence(
                                [{"point_name": f"{opts['button_key']}-预备", "position": plan["approach_q"], "speed_ratio": opts["speed_ratio"], "dwell_seconds": 0.25}],
                                user_id, controller_token, opts["speed_ratio"],
                            )
                            moved_from_observe = True
                        ok, reason, after_verify, after_guard = self._run_step_probe(
                            opts, plan, attempt_press_mm, tcp_mm, before_verify, before_guard, user_id, controller_token, attempt_log
                        )
                    else:
                        ok, reason, after_verify, after_guard, moved_from_observe = self._run_direct_press(
                            opts, plan, moved_from_observe, observe_joints, before_verify, before_guard, user_id, controller_token, attempt_log
                        )
                finally:
                    if moved_from_observe:
                        retract_steps = [{"point_name": f"{opts['button_key']}-退离", "position": plan["retreat_q"] if plan["retreat_ok"] else plan["approach_q"], "speed_ratio": opts["speed_ratio"], "dwell_seconds": 0.2}]
                        if opts["return_to_observe"]:
                            retract_steps.append({"point_name": f"{opts['button_key']}-归位", "position": list(observe_joints), "speed_ratio": opts["speed_ratio"], "dwell_seconds": 0.2})
                        self._execute_joint_sequence(retract_steps, user_id, controller_token, opts["speed_ratio"])

                attempt_log.update(scpi_before=before_verify, scpi_after=after_verify, guard_before=before_guard, guard_after=after_guard, verified=ok, reason=reason)
                attempts.append(attempt_log)
                final_reason = reason
                if ok:
                    overall_ok = True
                    break
            except Exception as exc:
                attempt_log.update(verified=False, error=str(exc))
                attempts.append(attempt_log)
                final_reason = str(exc)

        record = {
            "ok": overall_ok, "dry_run": opts["dry_run"], "button": opts["button_key"],
            "label": opts["profile"].get("label", opts["button_key"]), "device_id": opts["device_id"],
            "pre_setup": pre_setup_logs, "verify_scpi": opts["verify_scpi"], "guard_scpi": opts["guard_scpi"],
            "attempts_used": len(attempts), "max_attempts": opts["max_attempts"], "attempts": attempts,
            "reason": final_reason, "elapsed_seconds": round(time.monotonic() - started_at, 2), "finished_at": _now_iso(),
        }
        record["evidence_path"] = self._save_evidence(f"press_{opts['button_key']}", record)
        return record

    def run_functional_check(
        self,
        payload: dict[str, Any],
        user_id: str = "system",
        controller_token: str = "",
    ) -> dict[str, Any]:
        """Run end-to-end automated functional check with optional single-shot batch localization.

        When single_shot_batch is True (default), captures one RGB-D snapshot at the initial
        observation pose to solve all button 3D positions upfront; after each intermediate press
        the arm retracts backward by retreat_distance_mm (default 90 mm) and transits directly to
        the next button, returning to the observation pose once at the end (or on early failure).
        """
        started_at = time.monotonic()
        buttons = payload.get("buttons") or ["Default", "CH1", "Auto"]
        if not isinstance(buttons, list) or not buttons:
            raise ValueError("buttons 必须为非空按键列表")
        device_id = payload.get("device_id")
        dry_run = bool(payload.get("dry_run", True))
        single_shot_batch = bool(payload.get("single_shot_batch", True))
        speed_ratio = max(0.05, min(float(payload.get("speed_ratio", 0.18)), 0.4))
        retreat_mm = max(
            MIN_TRANSIT_RETREAT_MM,
            min(float(payload.get("retreat_distance_mm", DEFAULT_TRANSIT_RETREAT_MM)), MAX_TRANSIT_RETREAT_MM),
        )

        active_handeye = self.handeye.active() if self.handeye is not None else None
        if not active_handeye:
            raise ValueError("尚未激活手眼标定外参，请先使用当前相机完成手眼标定")
        init_state = self._require_robot_ready(dry_run=dry_run)
        observe_joints = numbers((init_state.get("sample") or {}).get("position"), 6)

        shared_snapshot_id = None
        batch_targets: dict[str, dict[str, Any]] = {}
        if single_shot_batch:
            shared_snapshot_id, batch_targets = self._prepare_batch_targets(
                [str(b) for b in buttons], payload, init_state, active_handeye
            )

        step_results = []
        all_passed = True
        returned_to_observe = True
        try:
            for idx, btn in enumerate(buttons):
                btn_key = str(btn).strip()
                is_last = idx == len(buttons) - 1
                step_return = True if (not single_shot_batch or is_last) else False
                step_payload = {
                    **payload,
                    "button": btn_key,
                    "observe_joints": list(observe_joints),
                    "return_to_observe": step_return,
                    "retreat_distance_mm": retreat_mm,
                    "pre_scpi": [] if btn_key == "Auto" else PANEL_BUTTON_PROFILES.get(btn_key, {}).get("pre_scpi", []),
                }
                if single_shot_batch and btn_key in batch_targets:
                    step_payload["precomputed_target"] = batch_targets[btn_key]
                res = self.execute_visual_press(step_payload, user_id=user_id, controller_token=controller_token)
                step_results.append(res)
                if not dry_run:
                    returned_to_observe = step_return
                if not res["ok"]:
                    all_passed = False
                    if payload.get("stop_on_failure", True):
                        break
        finally:
            if not dry_run and not returned_to_observe:
                try:
                    self._execute_joint_sequence(
                        [{"point_name": "批量按压-统一归位", "position": list(observe_joints), "speed_ratio": speed_ratio, "dwell_seconds": 0.2}],
                        user_id,
                        controller_token,
                        speed_ratio,
                    )
                except Exception:
                    pass

        waveform_readings: dict[str, Any] = {}
        if all_passed and not dry_run and device_id and self.device_connections is not None:
            time.sleep(0.8)
            for key, cmd in (
                ("tdiv", "TDIV?"),
                ("vdiv", "C1:VDIV?"),
                ("period", "C1:PAVA? PER"),
                ("frequency", "C1:PAVA? FREQ"),
                ("vpp", "C1:PAVA? PKPK"),
            ):
                try:
                    waveform_readings[key] = self._send_scpi(device_id, cmd)
                except Exception as exc:
                    waveform_readings[key] = f"ERROR: {exc}"

        summary = {
            "ok": all_passed,
            "dry_run": dry_run,
            "single_shot_batch": single_shot_batch,
            "shared_snapshot_id": shared_snapshot_id,
            "retreat_distance_mm": round(retreat_mm, 2),
            "project": "SDS1102A 工作正常性检查（机械臂视觉闭环）",
            "buttons": buttons,
            "passed_steps": sum(1 for item in step_results if item["ok"]),
            "total_steps": len(buttons),
            "steps": step_results,
            "waveform_readings": waveform_readings,
            "elapsed_seconds": round(time.monotonic() - started_at, 2),
            "finished_at": _now_iso(),
        }
        summary["evidence_path"] = self._save_evidence("functional_check", summary)
        return summary
