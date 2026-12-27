"""Safe, local eye-in-hand calibration sessions.

The collector never commands the robot.  It only pairs a browser RGB frame
with the fresh end-pose reported by the Y1 runtime.  The calculation is
performed after enough stationary samples have been collected.
"""
from __future__ import annotations

import base64
import json
import math
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class HandEyeCalibration:
    PATTERN = (9, 6)  # inner corners, matching the supplied board
    MIN_SAMPLES = 10
    RECOMMENDED_SAMPLES = 15

    @staticmethod
    def _solve_hand_eye_fallback(robot_r, robot_t, target_r, target_t):
        """Solve AX=XB via decoupled SO(3) rotation + linear translation least squares."""
        def tf(r, t):
            out = np.eye(4, dtype=float); out[:3, :3] = np.asarray(r, float)
            out[:3, 3] = np.asarray(t, float).reshape(3); return out
        def inv(a):
            out = np.eye(4, dtype=float); out[:3, :3] = a[:3, :3].T
            out[:3, 3] = -out[:3, :3] @ a[:3, 3]; return out
        gs = [tf(r, t) for r, t in zip(robot_r, robot_t)]
        cs = [tf(r, t) for r, t in zip(target_r, target_t)]
        pairs = []
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                a = inv(gs[j]) @ gs[i]
                b = cs[j] @ inv(cs[i])
                ang = float(np.linalg.norm(Rotation.from_matrix(a[:3, :3]).as_rotvec()))
                if ang > math.radians(2.0):
                    pairs.append((a, b))
        if len(pairs) < 3:
            pairs = [
                (inv(gs[j]) @ gs[i], cs[j] @ inv(cs[i]))
                for i in range(len(gs)) for j in range(i + 1, len(gs))
                if np.linalg.norm((inv(gs[j]) @ gs[i])[:3, 3]) + np.linalg.norm((cs[j] @ inv(cs[i]))[:3, 3]) > 1e-6
            ]
        if len(pairs) < 3:
            raise ValueError("有效相对运动不足，无法求解手眼变换")
        def rot_residual(rv):
            r = Rotation.from_rotvec(rv).as_matrix()
            return np.concatenate([(a[:3, :3] @ r - r @ b[:3, :3]).reshape(-1) for a, b in pairs])
        sol = least_squares(rot_residual, np.zeros(3), loss="soft_l1", max_nfev=4000)
        if not sol.success or not np.isfinite(sol.x).all():
            raise ValueError("相对运动退化，无法求解手眼变换")
        r_x = Rotation.from_rotvec(sol.x).as_matrix()
        mat = np.vstack([a[:3, :3] - np.eye(3) for a, _ in pairs])
        rhs = np.concatenate([r_x @ b[:3, 3] - a[:3, 3] for a, b in pairs])
        t_x, _, _, _ = np.linalg.lstsq(mat, rhs, rcond=None)
        if not np.isfinite(t_x).all():
            raise ValueError("相对运动退化，无法求解手眼平移")
        return r_x, t_x.reshape(3, 1)

    @staticmethod
    def _refine_hand_eye_bundle(
        object_points: np.ndarray,
        img_corners: list[np.ndarray],
        matrix: np.ndarray,
        dist: np.ndarray,
        robot_r: list[np.ndarray],
        robot_t: list[np.ndarray],
        target_r: list[np.ndarray],
        target_t: list[np.ndarray],
        r_init: np.ndarray,
        t_init: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Jointly refine (R_cam_tool, t_cam_tool) and stationary board pose directly in pixel space.

        Eliminates the 3-5x translation noise amplification inherent in two-stage solvePnP -> AX=XB
        when the calibration board subtends a small solid angle.
        """
        obj = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
        k_mat = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
        d_vec = np.asarray(dist, dtype=np.float64).reshape(-1, 1)
        r0 = np.asarray(r_init, dtype=np.float64).reshape(3, 3)
        t0 = np.asarray(t_init, dtype=np.float64).reshape(3)
        g_list = [(np.asarray(r, dtype=np.float64).reshape(3, 3), np.asarray(t, dtype=np.float64).reshape(3, 1))
                  for r, t in zip(robot_r, robot_t)]
        obs_list = [np.asarray(c, dtype=np.float64).reshape(-1, 2) for c in img_corners]
        b_rots = [r_bt @ r0 @ np.asarray(rc, dtype=np.float64) for (r_bt, _), rc in zip(g_list, target_r)]
        b_trans = [r_bt @ (r0 @ np.asarray(tc, dtype=np.float64).reshape(3) + t0) + t_bt.reshape(3)
                   for (r_bt, t_bt), tc in zip(g_list, target_t)]
        x0 = np.concatenate([
            Rotation.from_matrix(r0).as_rotvec(),
            t0,
            Rotation.from_matrix(b_rots).mean().as_rotvec(),
            np.median(b_trans, axis=0),
        ])

        def residual(params: np.ndarray) -> np.ndarray:
            r_ct = Rotation.from_rotvec(params[0:3]).as_matrix()
            t_ct = params[3:6].reshape(3, 1)
            r_bo = Rotation.from_rotvec(params[6:9]).as_matrix()
            t_bo = params[9:12].reshape(3, 1)
            p_base = (r_bo @ obj.T) + t_bo
            errs = []
            for (r_bt, t_bt), uv_obs in zip(g_list, obs_list):
                p_cam = r_ct.T @ (r_bt.T @ (p_base - t_bt) - t_ct)
                if np.any(p_cam[2] <= 1.0):
                    return np.full(len(g_list) * len(obj) * 2, 1e3, dtype=np.float64)
                proj, _ = cv2.projectPoints(p_cam.T, np.zeros(3), np.zeros(3), k_mat, d_vec)
                errs.append((proj.reshape(-1, 2) - uv_obs).reshape(-1))
            return np.concatenate(errs)

        sol = least_squares(residual, x0, loss="soft_l1", f_scale=1.0, max_nfev=4000)
        if not sol.success or not np.isfinite(sol.x).all():
            raw_err = residual(x0)
            return r0, t0.reshape(3, 1), math.sqrt(float(np.mean(raw_err ** 2)))
        r_opt = Rotation.from_rotvec(sol.x[0:3]).as_matrix()
        t_opt = sol.x[3:6].reshape(3, 1)
        global_rms = math.sqrt(float(np.mean(sol.fun ** 2)))
        return r_opt, t_opt, global_rms

    def __init__(self, root: Path):
        self.root = Path(root) / "data" / "handeye"
        self.root.mkdir(parents=True, exist_ok=True)
        self.active_path = self.root / "active.json"
        self.sessions: dict[str, dict] = {}

    def active(self) -> dict | None:
        """Return the last successfully calculated calibration profile."""
        try:
            if self.active_path.is_file():
                value = json.loads(self.active_path.read_text(encoding="utf-8"))
                if isinstance(value, dict) and isinstance(value.get("result"), dict):
                    return value
        except (OSError, ValueError, TypeError):
            pass
        return None

    @staticmethod
    def transform_camera_point(camera_xyz_mm, robot_pose, profile):
        """Transform a camera optical point into the robot base frame."""
        result = profile.get("result") if isinstance(profile, dict) else None
        if not isinstance(result, dict) or not isinstance(robot_pose, (list, tuple)) or len(robot_pose) < 6:
            raise ValueError("当前没有可用的手眼标定或末端位姿")
        p = np.asarray(camera_xyz_mm, dtype=float).reshape(3)
        r_ct = np.asarray(result.get("camera_to_tool_rotation"), dtype=float).reshape(3, 3)
        t_ct = np.asarray(result.get("camera_to_tool_translation_mm"), dtype=float).reshape(3)
        x, y, z, rr, pp, yy = [float(v) for v in robot_pose[:6]]
        cr, sr, cp, sp, cy, sy = math.cos(rr), math.sin(rr), math.cos(pp), math.sin(pp), math.cos(yy), math.sin(yy)
        r_bt = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                         [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                         [-sp, cp*sr, cp*cr]], dtype=float)
        p_tool = r_ct @ p + t_ct
        p_base = r_bt @ p_tool + np.asarray([x, y, z], dtype=float) * 1000.0
        if not np.isfinite(p_base).all():
            raise ValueError("手眼坐标转换结果无效")
        return [round(float(v), 2) for v in p_base]

    def start(self, square_size_mm: float = 20.0) -> dict:
        if not math.isfinite(float(square_size_mm)) or not 5 <= float(square_size_mm) <= 100:
            raise ValueError("标定板方格尺寸应为 5～100 mm")
        sid = uuid.uuid4().hex[:12]
        session = {
            "id": sid, "pattern": list(self.PATTERN),
            "square_size_mm": float(square_size_mm), "samples": [],
            "created_at": time.time(), "result": None,
        }
        self.sessions[sid] = session
        self._save(session)
        return self.summary(session)

    def get(self, sid: str) -> dict:
        session = self.sessions.get(sid)
        if session is None:
            path = self.root / sid / "session.json"
            if not path.is_file():
                raise LookupError("标定会话不存在")
            session = json.loads(path.read_text(encoding="utf-8"))
            self.sessions[sid] = session
        return session

    @staticmethod
    def _pose_diversity(samples: list[dict]) -> tuple[float, list[float]]:
        if len(samples) < 2:
            return 0.0, [0.0, 0.0, 0.0]
        poses = np.asarray([s["pose"][:6] for s in samples], dtype=float)
        xyz_mm = poses[:, :3] * 1000.0
        pose_spread = float(np.linalg.norm(xyz_mm.max(axis=0) - xyz_mm.min(axis=0)))
        rpy_deg = np.degrees(poses[:, 3:6])
        rpy_spread = [round(float(v), 1) for v in (rpy_deg.max(axis=0) - rpy_deg.min(axis=0))]
        return round(pose_spread, 2), rpy_spread

    @staticmethod
    def _evaluate_calibration_quality(
        samples: list[dict],
        robot_r: list[np.ndarray],
        robot_t: list[np.ndarray],
        t_target_cam: list[np.ndarray],
        r_cam_tool: np.ndarray,
        t_cam_tool: np.ndarray,
    ) -> dict:
        pose_spread_mm, rpy_spread_deg = HandEyeCalibration._pose_diversity(samples)
        t_vec = np.asarray(t_cam_tool, dtype=float).reshape(3)
        offset_norm_mm = round(float(np.linalg.norm(t_vec)), 2)
        origins = []
        for r_bt, t_bt, t_tc in zip(robot_r, robot_t, t_target_cam):
            p_tool = r_cam_tool @ np.asarray(t_tc, dtype=float).reshape(3) + t_vec
            p_base = r_bt @ p_tool + np.asarray(t_bt, dtype=float).reshape(3)
            origins.append(p_base)
        pts = np.asarray(origins, dtype=float)
        board_std_mm = round(float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1)))), 2) if len(pts) else 0.0
        warnings: list[str] = []
        severe = False
        if pose_spread_mm < 35.0:
            warnings.append(f"末端平移跨度偏小（{pose_spread_mm:.1f} mm，建议 ≥ 40 mm），深度方向外参易失真")
        if min(rpy_spread_deg) < 8.0:
            warnings.append(
                f"腕部三轴姿态角跨度不足（Roll/Pitch/Yaw：{rpy_spread_deg[0]}°/{rpy_spread_deg[1]}°/{rpy_spread_deg[2]}°，建议各轴 ≥ 10°）"
            )
            if min(rpy_spread_deg) < 4.0:
                severe = True
        if offset_norm_mm > 140.0:
            warnings.append(f"相机相对末端平移量偏大（{offset_norm_mm:.1f} mm），外参可能退化，建议增大姿态与距离跨度重采")
            severe = True
        if board_std_mm > 12.0:
            warnings.append(f"标定板三维反投影一致性偏大（±{board_std_mm:.1f} mm），建议剔除模糊/晃动样本后重算")
            if board_std_mm > 20.0:
                severe = True
        grade = "poor" if severe else ("warning" if warnings else "good")
        return {
            "pose_spread_mm": pose_spread_mm,
            "rpy_spread_deg": rpy_spread_deg,
            "camera_offset_norm_mm": offset_norm_mm,
            "board_origin_std_mm": board_std_mm,
            "quality_grade": grade,
            "quality_warnings": warnings,
        }

    def summary(self, session: dict) -> dict:
        samples = session.get("samples", [])
        pose_spread, rpy_spread = self._pose_diversity(samples)
        return {
            "id": session["id"], "pattern": session["pattern"],
            "square_size_mm": session["square_size_mm"],
            "sample_count": len(samples),
            "attempt_count": session.get("attempt_count", len(samples)),
            "rejected_count": len(session.get("rejections", [])),
            "rejections": session.get("rejections", [])[-30:],
            "last_attempt": session.get("last_attempt"),
            "minimum_samples": self.MIN_SAMPLES,
            "capture_protocol": "checked-photo-v1",
            "recommended_samples": self.RECOMMENDED_SAMPLES,
            "result": session.get("result"),
            "pose_spread_mm": pose_spread,
            "rpy_spread_deg": rpy_spread,
            "quality_hint": self._quality_hint(samples, pose_spread, rpy_spread),
            "samples": [
                {k: sample.get(k) for k in ("index", "captured_at", "pose", "corner_rms", "image_size")}
                for sample in session.get("samples", [])
            ],
        }

    @staticmethod
    def _quality_hint(samples: list[dict], pose_spread_mm: float, rpy_spread_deg: list[float] | None = None) -> str:
        if not samples:
            return "等待第 1 组姿态"
        rpy = rpy_spread_deg or [0.0, 0.0, 0.0]
        if len(samples) < 5:
            return f"继续采集（平移 {pose_spread_mm:.0f} mm，R/P/Y {rpy[0]:.0f}°/{rpy[1]:.0f}°/{rpy[2]:.0f}°）"
        if pose_spread_mm < 35 or min(rpy) < 8:
            return f"姿态跨度偏小（平移 {pose_spread_mm:.0f} mm，R/P/Y {rpy[0]:.0f}°/{rpy[1]:.0f}°/{rpy[2]:.0f}°），建议增大上下/左右与腕部旋转"
        if len(samples) < 15:
            return f"姿态跨度良好（平移 {pose_spread_mm:.0f} mm，R/P/Y {rpy[0]:.0f}°/{rpy[1]:.0f}°/{rpy[2]:.0f}°），建议继续到 15～18 组"
        return f"样本与姿态跨度已达标（平移 {pose_spread_mm:.0f} mm，R/P/Y {rpy[0]:.0f}°/{rpy[1]:.0f}°/{rpy[2]:.0f}°）"

    @staticmethod
    def _normalize_factory_intrinsics(raw, image_size: tuple[int, int]) -> dict | None:
        if not isinstance(raw, dict):
            return None
        w, h = int(image_size[0]), int(image_size[1])
        try:
            fx, fy = float(raw["fx"]), float(raw["fy"])
            cx, cy = float(raw["cx"]), float(raw["cy"])
            rw = int(raw.get("width", w))
            rh = int(raw.get("height", h))
        except (KeyError, TypeError, ValueError):
            return None
        if rw != w or rh != h or not all(math.isfinite(v) for v in (fx, fy, cx, cy)):
            return None
        if fx <= 100 or fy <= 100 or not (0 < cx < w and 0 < cy < h):
            return None
        raw_dist = raw.get("dist_coeffs") if raw.get("dist_coeffs") is not None else raw.get("coeffs")
        dist = [0.0, 0.0, 0.0, 0.0, 0.0]
        if isinstance(raw_dist, (list, tuple)) and len(raw_dist) >= 5:
            try:
                cand = [float(v) for v in raw_dist[:5]]
                if all(math.isfinite(v) for v in cand):
                    dist = cand
            except (TypeError, ValueError):
                pass
        return {"width": w, "height": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "dist_coeffs": dist}

    def add_sample(self, sid: str, image_data: str, robot_state: dict, camera_intrinsics: dict | None = None) -> dict:
        session = self.get(sid)
        session["attempt_count"] = session.get("attempt_count", len(session.get("samples", []))) + 1
        try:
            self._add_sample(sid, image_data, robot_state, camera_intrinsics)
            session["last_attempt"] = {"accepted": True, "reason": "图像检查通过"}
        except ValueError as exc:
            row = {"attempt": session["attempt_count"], "accepted": False,
                   "reason": str(exc), "time": time.time()}
            session.setdefault("rejections", []).append(row)
            session["last_attempt"] = row
        self._save(session)
        return self.summary(session)

    @staticmethod
    def image_quality(gray, points):
        """Conservative pixel-space acquisition gates, not an accuracy certificate."""
        cols, rows = HandEyeCalibration.PATTERN
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if len(points) != cols * rows or not np.isfinite(points).all():
            raise ValueError("标定板角点不完整，需要全部 54 个内角点")
        grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32)
        homography, _ = cv2.findHomography(grid, points, 0)
        if homography is None:
            raise ValueError("标定板投影退化，请减小倾角")
        # Inner corners alone may fit even when the outer squares are cropped.
        outer = np.float32([[[-1, -1], [cols, -1], [cols, rows], [-1, rows]]])
        boundary = cv2.perspectiveTransform(outer, homography)[0]
        h, w = gray.shape
        margin = max(8, min(w, h) * .02)
        if (not np.isfinite(boundary).all() or boundary[:, 0].min() < margin or
                boundary[:, 1].min() < margin or boundary[:, 0].max() > w-margin or
                boundary[:, 1].max() > h-margin):
            raise ValueError("标定板外边界不完整或贴近画面边缘，请退远或调整视角")
        lattice = points.reshape(rows, cols, 2)
        pitch = min(float(np.linalg.norm(np.diff(lattice, axis=0), axis=2).min()),
                    float(np.linalg.norm(np.diff(lattice, axis=1), axis=2).min()))
        area_ratio = abs(cv2.contourArea(boundary)) / (w*h)
        if pitch < 12 or area_ratio < .03:
            raise ValueError("标定板过小或倾角过大，请靠近并减小倾角")
        mask = np.zeros_like(gray, dtype=np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(points).astype(np.int32), 255)
        roi = gray[mask > 0]
        contrast = float(np.percentile(roi, 90)-np.percentile(roi, 10))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F)[mask > 0].var())
        if contrast < 45:
            raise ValueError("标定板黑白对比不足，请调整照明和曝光")
        if sharpness < 40:
            raise ValueError("标定板图像模糊，请停稳并检查对焦")
        return dict(sharpness=round(sharpness, 2), contrast=round(contrast, 2),
                    area_ratio=round(area_ratio, 4), min_pitch_px=round(pitch, 2))

    def _add_sample(self, sid: str, image_data: str, robot_state: dict, camera_intrinsics: dict | None = None) -> dict:
        session = self.get(sid)
        if robot_state.get("moving") or robot_state.get("arming"):
            raise ValueError("机械臂尚未停稳，不保存当前照片")
        if not isinstance(image_data, str) or "," not in image_data:
            raise ValueError("请提供当前彩色画面的 PNG 数据")
        sample = robot_state.get("sample") if isinstance(robot_state, dict) else None
        pose = sample.get("pose") if isinstance(sample, dict) else None
        if not isinstance(pose, list) or len(pose) < 6 or not all(math.isfinite(float(v)) for v in pose[:6]):
            raise ValueError("当前没有完整的末端位姿反馈，请先连接并等待实时反馈")
        if not robot_state.get("fresh"):
            raise ValueError("末端反馈已过期，请停稳机械臂后重试")
        try:
            raw = base64.b64decode(image_data.split(",", 1)[1], validate=True)
        except Exception as exc:
            raise ValueError("彩色图像数据无效") from exc
        array = np.frombuffer(raw, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法读取当前彩色图像")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, self.PATTERN, None)
        if not found:
            raise ValueError("当前画面未识别到 9×6 标定板角点，请调整视角后重试")
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        points = corners.reshape(-1, 2)
        quality = self.image_quality(gray, points)
        for previous in session.get("samples", []):
            if previous["image_size"] != [gray.shape[1], gray.shape[0]]:
                raise ValueError("图像分辨率发生变化，请恢复原设置或开始新标定")
            if float(np.sqrt(np.mean((points - np.asarray(previous["corners"]))**2))) < 3:
                raise ValueError(f"与第 {previous['index']} 组画面重复，不计入有效样本")
            old_pose = np.asarray(previous["pose"])
            angular = Rotation.from_euler('xyz', old_pose[3:6]).inv() * Rotation.from_euler('xyz', pose[3:6])
            if np.linalg.norm(old_pose[:3]-np.asarray(pose[:3])) < .002 and angular.magnitude() < np.radians(2):
                raise ValueError(f"与第 {previous['index']} 组机械臂姿态重复")
        index = len(session.get("samples", [])) + 1
        folder = self.root / sid
        folder.mkdir(parents=True, exist_ok=True)
        filename = f"sample_{index:02d}.png"
        if not cv2.imwrite(str(folder / filename), image):
            raise ValueError("图像保存失败，请检查磁盘权限")
        corners_list = points.astype(float).tolist()
        sample_info = {
            "index": index, "captured_at": time.time(), "pose": [float(v) for v in pose[:6]],
            "image": filename, "image_size": [int(gray.shape[1]), int(gray.shape[0])],
            "corners": corners_list,
            "image_quality": quality,
            "corner_rms": float(np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1)))),
        }
        session.setdefault("samples", []).append(sample_info)
        normalized_intr = self._normalize_factory_intrinsics(camera_intrinsics, (int(gray.shape[1]), int(gray.shape[0])))
        if normalized_intr is not None:
            session["factory_intrinsics"] = normalized_intr
        session["result"] = None
        self._save(session)
        return self.summary(session)

    def delete_sample(self, sid: str, index: int) -> dict:
        session = self.get(sid)
        samples = session.get("samples", [])
        if index < 1 or index > len(samples):
            raise LookupError("标定样本不存在")
        folder = self.root / sid
        old = samples.pop(index - 1)
        try:
            (folder / old.get("image", "")).unlink(missing_ok=True)
        except OSError:
            pass
        staged = []
        for sample in samples:
            old_name = sample.get("image", "")
            if old_name and (folder / old_name).exists():
                temp = folder / (old_name + ".tmp")
                (folder / old_name).replace(temp)
                staged.append((temp, sample))
        for new_index, (temp, sample) in enumerate(staged, 1):
            new_name = f"sample_{new_index:02d}.png"
            temp.replace(folder / new_name)
            sample["index"] = new_index
            sample["image"] = new_name
        session["result"] = None
        self._save(session)
        return self.summary(session)

    def clear_samples(self, sid: str) -> dict:
        session = self.get(sid)
        folder = self.root / sid
        for image in folder.glob("sample_*.png"):
            try:
                image.unlink()
            except OSError:
                pass
        session["samples"] = []
        session["attempt_count"] = 0
        session["rejections"] = []
        session["last_attempt"] = None
        session["result"] = None
        self._save(session)
        return self.summary(session)

    def calculate(self, sid: str) -> dict:
        session = self.get(sid)
        samples = session.get("samples", [])
        if len(samples) < self.MIN_SAMPLES:
            raise ValueError(f"至少需要 {self.MIN_SAMPLES} 组姿态，当前只有 {len(samples)} 组")
        cols, rows = self.PATTERN
        size = float(session["square_size_mm"])
        object_points = np.zeros((rows * cols, 3), np.float32)
        object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * size
        obj = [object_points] * len(samples)
        img = [np.asarray(s["corners"], np.float32) for s in samples]
        image_size = tuple(samples[0]["image_size"])
        for s in samples:
            stored = cv2.imread(str(self.root / sid / s["image"]), cv2.IMREAD_GRAYSCALE)
            if stored is None or s["image_size"] != list(image_size):
                raise ValueError(f"第 {s['index']} 组图像缺失或尺寸不一致，请删除并重新采集")
            try:
                self.image_quality(stored, s["corners"])
            except ValueError as exc:
                raise ValueError(f"第 {s['index']} 组未通过复核：{exc}，请删除并重采") from exc
        factory = self._normalize_factory_intrinsics(session.get("factory_intrinsics"), image_size)
        if factory is not None:
            matrix = np.array(
                [[factory["fx"], 0.0, factory["cx"]], [0.0, factory["fy"], factory["cy"]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            dist = np.asarray(factory["dist_coeffs"], dtype=np.float64).reshape(-1, 1)
            rms = None
            intrinsics_source = "camera_factory"
        else:
            w, h = image_size
            init_k = np.array(
                [[max(w, h) * 0.95, 0.0, w / 2.0], [0.0, max(w, h) * 0.95, h / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            cal_flags = (
                cv2.CALIB_USE_INTRINSIC_GUESS
                | cv2.CALIB_FIX_PRINCIPAL_POINT
                | cv2.CALIB_FIX_ASPECT_RATIO
                | cv2.CALIB_ZERO_TANGENT_DIST
                | cv2.CALIB_FIX_K3
            )
            rms, matrix, dist, _, _ = cv2.calibrateCamera(obj, img, image_size, init_k, None, flags=cal_flags)
            intrinsics_source = "chessboard_calibrated"
        r_target_cam, t_target_cam, robot_r, robot_t, sq_errors = [], [], [], [], []
        for corners, sample in zip(img, samples):
            ok, rvec, tvec = cv2.solvePnP(object_points, corners, matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                raise ValueError(f"第 {sample['index']} 组姿态求解失败")
            if rms is None:
                proj, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, dist)
                sq_errors.append(float(np.mean(np.sum((proj.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1))))
            r_target_cam.append(cv2.Rodrigues(rvec)[0]); t_target_cam.append(tvec)
            x, y, z, rr, pp, yy = [float(v) for v in sample["pose"]]
            cr, sr, cp, sp, cy, sy = math.cos(rr), math.sin(rr), math.cos(pp), math.sin(pp), math.cos(yy), math.sin(yy)
            R = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr], [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]], dtype=float)
            # Both OpenCV calibrateHandEye (R_gripper2base, t_gripper2base) and
            # _solve_hand_eye_fallback (inv(G_j) @ G_i @ X = X @ C_j @ inv(C_i))
            # expect the direct base<-tool transform (R, t), not its inverse.
            robot_r.append(R); robot_t.append((np.asarray([x, y, z], dtype=float) * 1000.0).reshape(3, 1))
        if rms is None:
            rms = math.sqrt(float(np.mean(sq_errors))) if sq_errors else 0.0
        methods = []
        if hasattr(cv2, "calibrateHandEye"):
            methods = [(getattr(cv2, "CALIB_HAND_EYE_TSAI", 0), "Tsai"),
                       (getattr(cv2, "CALIB_HAND_EYE_PARK", 1), "Park"),
                       (getattr(cv2, "CALIB_HAND_EYE_HORAUD", 2), "Horaud")]
        last_error = None
        R_cam_tool = t_cam_tool = None
        method_name = ""
        for method, label in methods:
            try:
                candidate_r, candidate_t = cv2.calibrateHandEye(robot_r, robot_t, r_target_cam, t_target_cam, method=method)
                if np.isfinite(candidate_r).all() and np.isfinite(candidate_t).all():
                    R_cam_tool, t_cam_tool, method_name = candidate_r, candidate_t, label
                    break
            except Exception as exc:
                last_error = exc
        if R_cam_tool is None or t_cam_tool is None:
            try:
                R_cam_tool, t_cam_tool = self._solve_hand_eye_fallback(robot_r, robot_t, r_target_cam, t_target_cam)
                method_name = "非 OpenCV 兼容求解"
            except Exception as exc:
                last_error = exc
        if R_cam_tool is None or t_cam_tool is None:
            raise ValueError("手眼变换计算失败：当前样本的角点或末端姿态组合退化；请继续改变关节角度/相机朝向后再计算") from last_error
        R_cam_tool, t_cam_tool, global_rms = self._refine_hand_eye_bundle(
            object_points, img, matrix, dist, robot_r, robot_t, r_target_cam, t_target_cam, R_cam_tool, t_cam_tool
        )
        method_name = f"{method_name} + 全局重投影精化"
        quality = self._evaluate_calibration_quality(samples, robot_r, robot_t, t_target_cam, R_cam_tool, t_cam_tool)
        if not math.isfinite(float(rms)) or rms > 1.5 or global_rms > 2.5:
            quality['quality_grade'] = 'poor'
            quality['quality_warnings'].append('重投影误差超限，请检查样本是否存在模糊或标定板移动后重采')
        result = {
            "sample_count": len(samples), "camera_matrix": matrix.tolist(), "dist_coeffs": dist.reshape(-1).tolist(),
            "camera_to_tool_rotation": R_cam_tool.tolist(),
            "camera_to_tool_translation_mm": t_cam_tool.reshape(-1).tolist(),
            "reprojection_rms_px": float(rms), "global_reprojection_rms_px": round(float(global_rms), 4),
            "calculation_method": method_name,
            "intrinsics_source": intrinsics_source,
            "calculated_at": time.time(), "units": "translation mm, rotation matrix",
            **quality,
        }
        activated = quality["quality_grade"] != "poor"
        result["activated"] = activated
        session["result"] = result
        self._save(session)
        if activated:
            self.active_path.write_text(json.dumps({
                "session_id": session["id"], "result": result,
                "activated_at": time.time(), "status": "active"
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.summary(session)

    def _save(self, session: dict) -> None:
        folder = self.root / session["id"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "session.json").write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
